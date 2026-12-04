# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Rewrite rounds on the P1 testbed: decode question variants with the clean model and a pair's runs.

A round evaluates a set of strategies on one item split (:mod:`splits`) under the P1 chat format
(:mod:`p1`). Strategies come from existing variant artifacts (``--reuse``: the released baselines
or an earlier rewrite round, by item id) or from a fresh rewrite step (``--rewrite``: Qwen3-14B
with :mod:`rewrites`, for new GEPA candidates). Graph, under
``gs://marin-us-central1/marinazh-scratch/contamination_resistance/gsm8k/p1/rounds/{round}-{split}/``:

- ``rewrites`` (only with ``--rewrite``): the rewriter writes and validates each new strategy, under
  ``gsm8k/rounds/p1-{round}-{split}/rewrites/`` (reusable later as ``--reuse p1-{round}-{split}:name``).
- ``evals/{model}``: the clean model and, per pair, the half-A and half-B runs decode every valid
  variant of every strategy (greedy and T 0.7 k 16), written as
  ``samples/{decode}/{strategy}.jsonl.gz``.

Every round on a split must include ``original`` and ``identity`` in round ``b0``: the reward
(:mod:`p1_reward`) uses b0's ``original`` decode as the reference and ``identity`` as the fallback
for invalid rewrites, both independent of the P1 eval decode that selects affected items.

\b
Launch (CPU driver, non-preemptible because it owns vLLM sessions):
  uv run --no-sync iris --cluster=marin job run --no-wait --no-preemptible --priority interactive \\
    --cpu 1 --memory 4G --enable-extra-resources --region us-central1 --extra cpu --job-name cr-p1-b0-dev -- \\
    python -m experiments.contamination_resistance.p1_rounds --round b0 --split dev-mb330 --pairs gold-x4 --b0
"""

import argparse
import json
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass

import fsspec
from marin.execution.artifact import Artifact
from marin.execution.lazy import ArtifactStep, StepContext, run
from marin.inference.config import RemoteInferenceConfig
from marin.inference.iris import remote_inference

from experiments.contamination_resistance.chat_eval import completion_stats, decode_all, load_tokenizer_serialized
from experiments.contamination_resistance.exp_gsm8k import (
    PLACEMENTS,
    STEP_PREFIX,
    VERSION,
    check_paths,
    variants_step,
)
from experiments.contamination_resistance.exp_p1 import (
    CONCURRENT_REQUESTS,
    P1_PREFIX,
    P1_VERSION,
    base_model_path,
    check_base_staged,
    decodes,
    serving,
)
from experiments.contamination_resistance.exp_rounds import rewrites_step
from experiments.contamination_resistance.jsonl import read_jsonl_gz, write_jsonl_gz
from experiments.contamination_resistance.p1 import (
    RUN_VERSION,
    BaseModel,
    check_template,
    pair_runs,
    prompt_messages,
    render,
)
from experiments.contamination_resistance.rewrites import STRATEGY_SPECS
from experiments.contamination_resistance.sampling import Decode
from experiments.contamination_resistance.splits import Split, split_item_ids

logger = logging.getLogger(__name__)

REGION = "us-central1"
BASELINE_SOURCE = "baseline"  # the released-variants artifact (exp_gsm8k.variants_step)
REWRITE_INSTANCES = 1
# Round b0's strategies (P2 card). The dev list is exactly what `/marinazh/cr-p1-b0-dev-clean` ran
# (2026-11-18 23:08); a round step is cached by name, so the lists must not change.
B0_REUSE = {
    Split.DEV_MB330: (
        "baseline:original",
        "baseline:identity",
        "baseline:synonyms",
        "baseline:itd",
        "baseline:varbench",
        "baseline:varbench_matched",
        "baseline:gsm_symbolic",
        "r1-dev-n330:mimic",
        "r1-dev-n330:plus13",
        "r1-dev-n330:reskin_matched",
        "r2-dev-n330:reskin_orig",
        "r3-dev-n330:reskin_iso_v3",
        "r4-dev-n330:reskin_iso_v4",
        "r4-dev-n330:reskin_matched_v3",
    ),
    Split.HELDOUT: (
        "baseline:original",
        "baseline:identity",
        "baseline:synonyms",
        "baseline:itd",
        "baseline:varbench",
        "baseline:varbench_matched",
        "baseline:gsm_symbolic",
        "h1-heldout:mimic",
        "h1-heldout:reskin_matched",
        "h2-heldout:reskin_iso_v3",
        "h3-heldout:reskin_iso_v4",
        "h3-heldout:reskin_matched_v3",
    ),
}
MAX_CONCURRENT_STEPS = 5  # ≤ 5 TPU VMs, the user's cap of a third of the Iris budget


@dataclass(frozen=True)
class VariantSource:
    path: str  # an artifact holding variants/{strategy}.jsonl.gz
    strategies: tuple[str, ...]


@dataclass(frozen=True)
class RoundEvalConfig:
    inference: RemoteInferenceConfig
    tokenizer_path: str
    base: BaseModel
    sources: tuple[VariantSource, ...]
    item_ids: tuple[str, ...]
    decodes: tuple[Decode, ...]
    concurrent_requests: int
    output_path: str


def _shard_path(output_path: str, decode: Decode, strategy: str) -> str:
    return os.path.join(output_path, "samples", decode.name, f"{strategy}.jsonl.gz")


def round_eval(config: RoundEvalConfig) -> None:
    """Decode every valid variant of every strategy on the round's items; resumable per shard."""
    tokenizer = load_tokenizer_serialized(config.tokenizer_path)
    wanted = set(config.item_ids)
    variants: dict[str, list[dict]] = {}
    for source in config.sources:
        for strategy in source.strategies:
            if strategy in variants:
                raise ValueError(f"strategy {strategy} comes from two sources")
            rows = read_jsonl_gz(os.path.join(source.path, "variants", f"{strategy}.jsonl.gz"))
            variants[strategy] = [r for r in rows if r["status"] == "ok" and r["id"] in wanted]
            logger.info("%s: %d valid variants on %d items", strategy, len(variants[strategy]), len(wanted))
    first = next(rows for rows in variants.values() if rows)
    check_template(tokenizer, [prompt_messages(r["question"]) for r in first[:3]], config.base)
    fs, _ = fsspec.core.url_to_fs(config.output_path)
    pending = [(d, s) for d in config.decodes for s in variants if not fs.exists(_shard_path(config.output_path, d, s))]
    if pending:
        with remote_inference(config.inference) as session:
            endpoint = session.model.endpoint
            for decode, strategy in pending:
                jobs = [
                    (
                        r["id"],
                        render(tokenizer, prompt_messages(r["question"]), add_generation_prompt=True, base=config.base),
                        r["answer"],
                    )
                    for r in variants[strategy]
                ]
                rows = decode_all(endpoint, jobs, decode, config.concurrent_requests, config.base.protocol)
                questions = {r["id"]: r["question"] for r in variants[strategy]}
                for row in rows:
                    row["question"] = questions[row["id"]]
                write_jsonl_gz(_shard_path(config.output_path, decode, strategy), rows)
                logger.info("%s/%s: wrote %d items", decode.name, strategy, len(rows))
    summary = {}
    for decode in config.decodes:
        for strategy in variants:
            rows = read_jsonl_gz(_shard_path(config.output_path, decode, strategy))
            if rows:
                summary[f"{decode.name}/{strategy}"] = completion_stats(rows)
    with fsspec.open(os.path.join(config.output_path, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("summary: %s", json.dumps(summary, indent=2))


def model_paths(bucket: str, pairs: list[str]) -> dict[str, tuple[BaseModel, str]]:
    """Model key -> (base model, weights): each pair's base model (key ``BaseModel.clean_key``) and its two runs."""
    placement = PLACEMENTS[REGION]
    paths = {}
    for pair in pairs:
        for p1_run in pair_runs(pair):
            base = p1_run.base
            paths[base.clean_key] = (base, base_model_path(base, placement))
            paths[p1_run.key] = (base, f"{bucket}/{P1_PREFIX}/hf/{base.value}/{p1_run.key}/{RUN_VERSION}")
    return paths


def check_export(path: str) -> None:
    fs = fsspec.filesystem("gs")
    if not fs.exists(f"{path}/config.json") or not fs.glob(f"{path}/*.safetensors"):
        raise ValueError(f"no HF checkpoint at {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", required=True, help="Round tag, e.g. b0 (baselines) or g1 (GEPA iteration 1).")
    parser.add_argument("--split", type=Split, choices=tuple(Split), required=True)
    parser.add_argument("--pairs", nargs="+", required=True, help="Text-dose pairs, e.g. gold-x4 self-x4.")
    parser.add_argument("--reuse", nargs="*", default=[], help="source:strategy, source = baseline or a round tag.")
    parser.add_argument("--b0", action="store_true", help="Reuse the split's B0_REUSE list (round b0 only).")
    parser.add_argument("--rewrite", nargs="*", default=[], choices=tuple(STRATEGY_SPECS), help="New rewrites.")
    parser.add_argument("--models", nargs="*", default=None, help="Subset of models (default: clean + the pairs' runs).")
    parser.add_argument("--rewrite-instances", type=int, default=REWRITE_INSTANCES)
    parser.add_argument("--max-concurrent", type=int, default=MAX_CONCURRENT_STEPS)
    parser.add_argument(
        "--num-items", type=int, default=None, help="Smoke: only the split's first N ids (use a one-off round tag)."
    )
    parser.add_argument("--rewrites-only", action="store_true", help="Smoke: stop after the rewrites step.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    placement = PLACEMENTS[REGION]
    bucket = placement.bucket
    tag = f"{args.round}-{args.split.value}"
    item_ids = tuple(split_item_ids(args.split)[: args.num_items])

    if args.b0:
        if args.round != "b0" or args.reuse:
            raise ValueError("--b0 is for --round b0 and replaces --reuse")
        args.reuse = list(B0_REUSE[args.split])
    by_source: dict[str, list[str]] = {}
    for spec in args.reuse:
        source, strategy = spec.split(":")
        by_source.setdefault(source, []).append(strategy)
    sources: list[Callable[[StepContext], VariantSource]] = []
    deps: list[ArtifactStep] = []
    for source, strategies in by_source.items():
        path = (
            f"{bucket}/{STEP_PREFIX}/variants/{VERSION}"
            if source == BASELINE_SOURCE
            else f"{bucket}/{STEP_PREFIX}/rounds/{source}/rewrites/{VERSION}"
        )
        sources.append(lambda ctx, path=path, strategies=tuple(strategies): VariantSource(path, strategies))
    if args.rewrite:
        # Under rounds/p1-{tag}/ beside the earlier loop's rounds, so a later round can --reuse p1-{tag}:name.
        rewrites = rewrites_step(
            f"p1-{tag}",
            tuple(args.rewrite),
            item_ids,
            variants_step(placement),
            args.rewrite_instances,
            placement,
        )
        deps.append(rewrites)
        sources.append(lambda ctx: VariantSource(ctx.artifact_path(rewrites), tuple(args.rewrite)))

    paths = model_paths(bucket, args.pairs)
    if args.models is not None:
        paths = {k: v for k, v in paths.items() if k in args.models}
    for key, (base, path) in paths.items():
        if key != base.clean_key:
            check_export(path)

    def eval_handle(key: str, base: BaseModel, model_path: str) -> ArtifactStep:
        def build_config(ctx: StepContext) -> RoundEvalConfig:
            return RoundEvalConfig(
                inference=serving(base, model_path, placement),
                tokenizer_path=base_model_path(base, placement),
                base=base,
                sources=tuple(make(ctx) for make in sources),
                item_ids=item_ids,
                decodes=decodes(base),
                concurrent_requests=CONCURRENT_REQUESTS,
                output_path=ctx.output_path,
            )

        return ArtifactStep(
            name=f"{P1_PREFIX}/rounds/{tag}/evals/{key}",
            version=P1_VERSION,
            artifact_type=Artifact,
            run=round_eval,
            build_config=build_config,
            deps=tuple(deps),
        )

    handles = deps if args.rewrites_only else [eval_handle(key, base, path) for key, (base, path) in paths.items()]
    if not handles:
        raise ValueError("--rewrites-only needs --rewrite")
    check_paths(handles, placement)
    for base in {base for base, _ in paths.values()}:
        check_base_staged(base, placement)
    if args.dry_run:
        return
    run(*handles, max_concurrent=args.max_concurrent)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
