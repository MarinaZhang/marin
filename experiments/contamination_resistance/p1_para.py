# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Paraphrase contamination on the P1 testbed (paper plan "if time"; after Hou et al. 2026).

The contamination text is C1's (the clean model's own correct solution of each item), but the question it answers is
a paraphrase of the test question rather than the question itself: Qwen3-14B (non-thinking) retells each test
question with the same story, numbers and question (`prompts/paraphrase_contam.txt`), the numbers must match,
as digits or with number words counted (`rewrites.finalize_same_quantities`), and the Qwen3-14B solver must reach the original answer (2 of 3 thinking samples).
Items without a valid paraphrase are left out of the contamination (their count is in the manifest). Run h trains on
the 24,000 seed-0 filler rows plus 4 copies of (paraphrase, own solution) for every covered item of half h, with the
P1 recipe (LR 5e-6, 1 epoch); the run of the other half is its control. Keys ``para-x4-lr5e-6-{A,B}``. A seed
replicate (``--seed 1``, keys ``para-x4-lr5e-6-s1-{A,B}``; round-2 plan Phase 5) keeps the same contamination rows and
draws the seed's own filler sample and row order, as C2 does for C1.

Steps, under ``gs://marin-us-central1/marinazh-scratch/contamination_resistance/gsm8k/``:

- ``rounds/p1-para-smoke/rewrites`` (first 20 test items) and ``rounds/p1-para-all-v2/rewrites`` (all 1,319):
  ``variants/paraphrase_contam.jsonl.gz`` (``exp_rounds.rewrites_step``).
- ``p1/train-data``, ``sft``, ``hf``, ``evals`` per run, as for every P1 run (``exp_p1.run_eval``).

\b
  uv run --no-sync iris --cluster=marin job run --no-wait --no-preemptible --priority interactive --cpu 1 \\
    --memory 4G --enable-extra-resources --region us-central1 --extra cpu --job-name cr-g-para-smoke -- \\
    python -m experiments.contamination_resistance.p1_para --stage paraphrase-smoke
"""

import argparse
import json
import logging
import os
from dataclasses import dataclass
from enum import StrEnum

import fsspec
from marin.execution.artifact import Artifact
from marin.execution.lazy import ArtifactStep, run
from marin.execution.remote import remote

from experiments.contamination_resistance.chat_eval import load_tokenizer_serialized
from experiments.contamination_resistance.exp_gsm8k import PLACEMENTS, check_paths, check_staged, variants_step
from experiments.contamination_resistance.exp_p1 import P1_PREFIX, base_model_path, clean_eval, data_step, run_eval
from experiments.contamination_resistance.exp_rounds import rewrites_step
from experiments.contamination_resistance.jsonl import read_jsonl_gz, write_jsonl_gz
from experiments.contamination_resistance.p1 import (
    FILLER_ROWS,
    NUM_TEST_ITEMS,
    RUN_VERSION,
    BaseModel,
    Half,
    LearningRate,
    Run,
    Text,
    conversation,
    half_of,
)
from experiments.contamination_resistance.p1_data import RUN_ROWS_DIR, filler_rows, run_rows, stored_filler

logger = logging.getLogger(__name__)

REGION = "us-central1"
BASE = BaseModel.LLAMA31
STRATEGY = "paraphrase_contam"
SMOKE_ITEMS = 20
DOSE = 4
LR = LearningRate.LR_5E6
SEEDS = (0, 1)  # seed 0 = C5; seed 1 = its replicate
FILLER_SOURCE = Run(
    Text.SELF, 1, Half.A, LearningRate.LR_1E5, seed=0, base=BASE
)  # stored rows that hold the seed-0 filler
STATUS_OK = "ok"


class Stage(StrEnum):
    PARAPHRASE_SMOKE = "paraphrase-smoke"
    PARAPHRASE = "paraphrase"
    RUN_ROWS = "run-rows"  # only the runs' training rows (CPU), to read them before the fine-tunes
    TRAIN = "train"


def para_run(half: Half, seed: int) -> Run:
    if seed not in SEEDS:
        raise ValueError(f"paraphrase pairs have seeds {SEEDS}, not {seed}")
    return Run(Text.PARA, DOSE, half, LR, seed, BASE)


def paraphrase_step(num_items: int | None) -> ArtifactStep:
    placement = PLACEMENTS[REGION]
    ids = tuple(f"test/{i:04d}" for i in range(NUM_TEST_ITEMS))[:num_items]
    # p1-para-all (2026-11-29 22:00) used the words-and-digits check alone (coverage 0.68); v2 accepts either multiset.
    tag = "p1-para-smoke" if num_items is not None else "p1-para-all-v2"
    return rewrites_step(tag, (STRATEGY,), ids, variants_step(placement), 1, placement)


def variants_path(step: ArtifactStep) -> str:
    path = os.path.join(step.path(PLACEMENTS[REGION].bucket), "variants", f"{STRATEGY}.jsonl.gz")
    fs, _ = fsspec.core.url_to_fs(path)
    if not fs.exists(path):
        raise ValueError(f"{path} does not exist; run --stage paraphrase first")
    return path


def half_paraphrases(path: str, half: Half) -> dict[str, str]:
    """Item id -> valid paraphrase, for the items of ``half`` that have one."""
    halves = half_of()
    return {r["id"]: r["question"] for r in read_jsonl_gz(path) if r["status"] == STATUS_OK and halves[r["id"]] == half}


@dataclass(frozen=True)
class ParaRowsConfig:
    data_path: str  # the P1 data artifact: the own-solution texts and the seed-0 filler
    tokenizer_path: str  # renders a seed-s filler sample (seed > 0)
    paraphrases_path: str
    run: Run
    num_rows: int  # the count the driver sized the fine-tune with
    output_path: str


def build_para_rows(config: ParaRowsConfig) -> None:
    """Filler plus 4 copies of (paraphrase, own solution) per covered item, shuffled as every P1 run."""
    paraphrases = half_paraphrases(config.paraphrases_path, config.run.half)
    targets = {t["id"]: t for t in read_jsonl_gz(os.path.join(config.data_path, "targets.jsonl.gz"))}
    contamination = [conversation(paraphrases[i], targets[i][Text.SELF.value]) for i in sorted(paraphrases)]
    if config.run.seed == 0:
        filler = stored_filler(config.data_path, FILLER_SOURCE)
    else:
        tokenizer = load_tokenizer_serialized(config.tokenizer_path)
        filler = [{"messages": r["messages"]} for r in filler_rows(tokenizer, FILLER_ROWS, config.run.seed, BASE)]
    rows = run_rows(contamination, DOSE, filler, config.run.seed)
    if len(rows) != config.num_rows:
        raise ValueError(f"{config.run.key}: built {len(rows)} rows, the driver expected {config.num_rows}")
    write_jsonl_gz(os.path.join(config.output_path, RUN_ROWS_DIR, "data.jsonl.gz"), rows)
    manifest = {"run": config.run.key, "num_rows": len(rows), "covered_items": sorted(paraphrases)}
    with fsspec.open(os.path.join(config.output_path, "manifest.json"), "w") as f:
        json.dump(manifest, f)
    logger.info("%s: %d rows, %d covered items", config.run.key, len(rows), len(paraphrases))


def run_rows_step(half: Half, seed: int) -> tuple[ArtifactStep, ArtifactStep, int]:
    """A run's rows step, the P1 data step, and the run's row count."""
    placement = PLACEMENTS[REGION]
    p1_run = para_run(half, seed)
    data = data_step(placement, clean_eval(placement, None, "evals", BASE), BASE)
    paraphrases = paraphrase_step(None)
    num_rows = FILLER_ROWS + DOSE * len(half_paraphrases(variants_path(paraphrases), half))
    rows = ArtifactStep(
        name=f"{P1_PREFIX}/train-data/{p1_run.key}",
        version=RUN_VERSION,
        artifact_type=Artifact,
        run=remote(build_para_rows, resources=placement.cpu_resources),
        build_config=lambda ctx: ParaRowsConfig(
            data_path=ctx.artifact_path(data),
            tokenizer_path=base_model_path(BASE, placement),
            paraphrases_path=os.path.join(ctx.artifact_path(paraphrases), "variants", f"{STRATEGY}.jsonl.gz"),
            run=p1_run,
            num_rows=num_rows,
            output_path=ctx.output_path,
        ),
        deps=(data, paraphrases),
    )
    return rows, data, num_rows


def build_graph(stage: Stage, seed: int | None) -> list[ArtifactStep]:
    if stage == Stage.PARAPHRASE_SMOKE:
        return [paraphrase_step(SMOKE_ITEMS)]
    if stage == Stage.PARAPHRASE:
        return [paraphrase_step(None)]
    assert seed is not None
    if stage == Stage.RUN_ROWS:
        return [run_rows_step(half, seed)[0] for half in Half]
    steps = []
    for half in Half:
        rows, data, num_rows = run_rows_step(half, seed)
        steps.append(run_eval(para_run(half, seed), PLACEMENTS[REGION], data, rows, num_rows))
    return steps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Stage, choices=tuple(Stage), required=True)
    parser.add_argument("--seed", type=int, default=None, help="run stages: data seed (0 = C5, 1 = its replicate).")
    parser.add_argument("--max-concurrent", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    placement = PLACEMENTS[REGION]
    run_stage = args.stage in (Stage.RUN_ROWS, Stage.TRAIN)
    if run_stage != (args.seed is not None):
        raise ValueError("--seed is required for the run stages and only there")
    handles = build_graph(args.stage, args.seed)
    check_paths(handles, placement)
    check_staged(base_model_path(BASE, placement))
    if args.dry_run:
        return
    run(*handles, max_concurrent=args.max_concurrent)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
