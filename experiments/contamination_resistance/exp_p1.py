# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""P1 testbed driver: clean chat eval -> P1 data -> per run SFT -> CPU HF re-export -> chat eval.

Design and rationale: :mod:`p1` and the P1 card in notes/experiment_plan.md. Every step writes under
``gs://marin-<region>/marinazh-scratch/contamination_resistance/gsm8k/p1/``. Stages, each launched
only after the previous one's checks pass (notes/research_protocol.md §2):

1. ``--stage smoke``: the clean model on the first 20 test items.
2. ``--stage data``: the clean model on all items, then the P1 data (needs the clean samples).
3. ``--stage rows`` (optional): only the runs' training rows, to read them before training.
4. ``--stage train --doses 4 --lrs 5e-6 --seeds 0``: rows, SFT, re-export and eval of each run.

Budget: the user capped this work at a third of the 75,000 Iris budget. A v5p-8 SFT job costs
~4,750 and a v5p-8 vLLM worker ~4,250, so ``--max-concurrent 5`` keeps the graph under ~24,000.

\b
Launch (a CPU driver in the same region):
  uv run --no-sync iris --cluster=marin job run --no-wait --priority interactive --cpu 1 --memory 4G \\
    --region us-central1 --extra cpu --job-name cr-p1-smoke -e WANDB_API_KEY "$WANDB_API_KEY" -- \\
    python -m experiments.contamination_resistance.exp_p1 --region us-central1 --stage smoke --lrs 5e-6 --seeds 0
"""

import argparse
import logging
from collections.abc import Callable
from enum import StrEnum

import fsspec
from fray.types import ResourceConfig
from marin.execution.artifact import Artifact
from marin.execution.lazy import ArtifactStep, StepContext, run
from marin.execution.remote import remote
from marin.inference.config import RemoteInferenceConfig
from rigging.filesystem.storage_path import prefix_join

from experiments.contamination_resistance.chat_eval import ChatEvalConfig, chat_eval
from experiments.contamination_resistance.exp_gsm8k import (
    BASE_MODEL_DIR,
    PLACEMENTS,
    STEP_PREFIX,
    Placement,
    check_paths,
    check_staged,
    served,
)
from experiments.contamination_resistance.hf_reexport import ReexportConfig, reexport_hf
from experiments.contamination_resistance.math500_reexport import FamilyReexportConfig, reexport_family_hf
from experiments.contamination_resistance.olmo3 import OLMO3_PATH, olmo3_inference
from experiments.contamination_resistance.p1 import (
    DOSES,
    RUN_VERSION,
    SAMPLED_TEMPERATURE,
    SEEDS,
    STORED_DOSES,
    TEST_ITEM_TEXTS,
    BaseModel,
    Half,
    LearningRate,
    Run,
    Text,
    num_train_steps,
)
from experiments.contamination_resistance.p1_data import (
    EOS_TOKEN_IDS,
    MODEL_TYPES,
    RUN_ROWS_DIR,
    DoseRowsConfig,
    P1DataConfig,
    RunRowsConfig,
    SeedRowsConfig,
    build_dose_rows,
    build_p1_data,
    build_seed_rows,
    copy_run_rows,
    p1_sft_spec,
)
from experiments.contamination_resistance.sampling import GREEDY, Decode
from experiments.sft.launcher import ArtifactDatasetSpec, sft_step

logger = logging.getLogger(__name__)

P1_PREFIX = f"{STEP_PREFIX}/p1"
P1_VERSION = "2026.11.18"
DECODES = (GREEDY, Decode("t0.7-k16", 16, 0.7))  # Llama's P1 decodes (other tracks import them)
SMOKE_ITEMS = 20
AUDIT_ITEMS = 100  # round-2 OLMo length audit (plan §O0)
# Marin-8B-Instruct, staged in us-central1 (Llama architecture; round-2 plan overnight item 10).
MARIN8B_PATH = (
    "gs://marin-us-central1/models/marin-community--marin-8b-instruct--0378f9c932bd64ca189d2f2ca5bd2fb076cba61d"
)
TRAIN_SMOKE_STEPS = 50  # round-2 plan §O1: a 50-step smoke of a new base model's recipe before its pair
TRAIN_SMOKE_EVAL_ITEMS = 50
CONCURRENT_REQUESTS = 96
MAX_CONCURRENT_STEPS = 5


def base_model_path(base: BaseModel, placement: Placement) -> str:
    """The base model's weights in the placement's region (OLMo 3 and Marin 8B are staged in us-central1 only)."""
    if base == BaseModel.LLAMA31:
        return placement.staged(BASE_MODEL_DIR)
    if placement.region != "us-central1":
        raise ValueError(f"{base} is staged in us-central1 only")
    return OLMO3_PATH if base == BaseModel.OLMO3 else MARIN8B_PATH


def check_base_staged(base: BaseModel, placement: Placement) -> None:
    """Llama's and Marin's copies are executor artifacts (status SUCCESS); OLMo 3 was staged by ``stage_models.py``."""
    path = base_model_path(base, placement)
    if base in (BaseModel.LLAMA31, BaseModel.MARIN8B):
        check_staged(path)
        return
    fs = fsspec.filesystem("gs")
    if not fs.exists(f"{path}/config.json") or not fs.glob(f"{path}/*.safetensors"):
        raise ValueError(f"no HF checkpoint staged at {path}")


def decodes(base: BaseModel) -> tuple[Decode, ...]:
    """Greedy and the base model's sampled decode (Llama: k 16; OLMo 3: k 8 as n = 1 requests)."""
    protocol = base.protocol
    return (GREEDY, Decode(protocol.sampled, protocol.num_samples, SAMPLED_TEMPERATURE))


def serving(base: BaseModel, model_path: str, placement: Placement) -> RemoteInferenceConfig:
    """One vLLM instance for ``model_path`` (the base model or a fine-tune of it), with its protocol's context."""
    if base == BaseModel.LLAMA31:
        return served(model_path, 1, placement)
    config = served(model_path, 1, placement, max_model_len=base.protocol.max_model_len)
    if base == BaseModel.MARIN8B:
        return config
    return olmo3_inference(config, base_model_path(base, placement))


class Stage(StrEnum):
    SMOKE = "smoke"
    AUDIT = "audit"  # the clean model on the first 100 test items under its protocol (round-2 OLMo length audit)
    CLEAN = "clean"  # the clean model on every test item (the source of the own-solution texts)
    DATA = "data"
    ROWS = "rows"  # only each run's training rows (CPU), to inspect them before the fine-tunes take TPUs
    TRAIN_SMOKE = "train-smoke"  # half A only: TRAIN_SMOKE_STEPS steps, export, eval on TRAIN_SMOKE_EVAL_ITEMS items
    TRAIN = "train"


def eval_step(
    name: str,
    version: str,
    base: BaseModel,
    model_path: Callable[[StepContext], str],
    placement: Placement,
    probe: ArtifactStep | None,
    num_items: int | None,
    deps: tuple[ArtifactStep, ...],
) -> ArtifactStep:
    def build_config(ctx: StepContext) -> ChatEvalConfig:
        return ChatEvalConfig(
            inference=serving(base, model_path(ctx), placement),
            tokenizer_path=base_model_path(base, placement),
            base=base,
            decodes=decodes(base),
            probe_path=prefix_join(ctx.artifact_path(probe), "probe.jsonl.gz") if probe else None,
            concurrent_requests=CONCURRENT_REQUESTS,
            output_path=ctx.output_path,
            num_items=num_items,
        )

    return ArtifactStep(
        name=name,
        version=version,
        artifact_type=Artifact,
        run=chat_eval,
        build_config=build_config,
        deps=deps,
    )


def clean_eval(placement: Placement, num_items: int | None, kind: str, base: BaseModel) -> ArtifactStep:
    return eval_step(
        f"{P1_PREFIX}/{kind}/{base.value}/clean",
        P1_VERSION,
        base,
        lambda ctx: base_model_path(base, placement),
        placement,
        probe=None,
        num_items=num_items,
        deps=(),
    )


def data_step(placement: Placement, clean: ArtifactStep, base: BaseModel) -> ArtifactStep:
    """The base model's P1 data: its own-solution texts, its filler sample, rows and probe (Llama's is ``p1/data``)."""
    return ArtifactStep(
        name=f"{P1_PREFIX}/{base.prefix}data",
        version=P1_VERSION,
        artifact_type=Artifact,
        run=remote(build_p1_data, resources=placement.cpu_resources),
        build_config=lambda ctx: P1DataConfig(
            clean_eval_path=ctx.artifact_path(clean),
            tokenizer_path=base_model_path(base, placement),
            base=base,
            output_path=ctx.output_path,
        ),
        deps=(clean,),
    )


def run_rows_step(p1_run: Run, placement: Placement, data: ArtifactStep) -> ArtifactStep:
    """The run's training rows as an artifact of their own.

    The SFT launcher keeps one token cache per dataset artifact (``{artifact}/train``), whatever the
    glob selects. Runs reading different files of the shared data artifact therefore all trained on
    whichever cache was built first (the void 2026.11.18 launch).
    """
    name = f"{P1_PREFIX}/train-data/{p1_run.key}"
    if p1_run.seed != 0:
        return ArtifactStep(
            name=name,
            version=RUN_VERSION,
            artifact_type=Artifact,
            run=remote(build_seed_rows, resources=placement.cpu_resources),
            build_config=lambda ctx: SeedRowsConfig(
                data_path=ctx.artifact_path(data),
                tokenizer_path=base_model_path(p1_run.base, placement),
                run=p1_run,
                output_path=ctx.output_path,
            ),
            deps=(data,),
        )
    if p1_run.dose not in STORED_DOSES:
        return ArtifactStep(
            name=name,
            version=RUN_VERSION,
            artifact_type=Artifact,
            run=remote(build_dose_rows, resources=placement.cpu_resources),
            build_config=lambda ctx: DoseRowsConfig(
                data_path=ctx.artifact_path(data),
                run=p1_run,
                stored_dose=max(STORED_DOSES),
                output_path=ctx.output_path,
            ),
            deps=(data,),
        )
    return ArtifactStep(
        name=name,
        version=RUN_VERSION,
        artifact_type=Artifact,
        run=remote(copy_run_rows, resources=placement.cpu_resources),
        build_config=lambda ctx: RunRowsConfig(
            source_path=prefix_join(ctx.artifact_path(data), f"data/{p1_run.rows_key}/train/data.jsonl.gz"),
            num_rows=p1_run.num_rows,
            output_path=ctx.output_path,
        ),
        deps=(data,),
    )


def export_step(p1_run: Run, key: str, placement: Placement, trained: ArtifactStep, init_path: str) -> ArtifactStep:
    """CPU re-export of the run's last checkpoint to HF (OLMo 3 via the family exporter, with the base config)."""

    def llama_config(ctx: StepContext) -> ReexportConfig:
        return ReexportConfig(
            checkpoints_path=prefix_join(ctx.artifact_path(trained), "checkpoints"),
            base_model_path=init_path,
            output_path=ctx.output_path,
        )

    def family_config(ctx: StepContext) -> FamilyReexportConfig:
        return FamilyReexportConfig(
            checkpoints_path=prefix_join(ctx.artifact_path(trained), "checkpoints"),
            base_model_path=init_path,
            model_type=MODEL_TYPES[p1_run.base],
            eos_token_ids=EOS_TOKEN_IDS[p1_run.base],
            output_path=ctx.output_path,
        )

    llama = p1_run.base in (BaseModel.LLAMA31, BaseModel.MARIN8B)  # Llama architecture: the base checkpoint's config
    return ArtifactStep(
        name=f"{P1_PREFIX}/hf/{p1_run.base.value}/{key}",
        version=RUN_VERSION,
        artifact_type=Artifact,
        run=remote(reexport_hf if llama else reexport_family_hf, resources=placement.export_resources),
        build_config=llama_config if llama else family_config,
        deps=(trained,),
    )


def train_export_eval(
    p1_run: Run,
    key: str,
    placement: Placement,
    data: ArtifactStep,
    rows: ArtifactStep,
    steps: int,
    eval_items: int | None,
) -> ArtifactStep:
    """SFT on ``rows`` for ``steps`` steps -> CPU re-export -> chat eval (with the probe), all named by ``key``."""
    base = p1_run.base
    init_path = base_model_path(base, placement)
    spec = p1_sft_spec(
        name=f"{P1_PREFIX}/sft/{base.value}/{key}",
        version=RUN_VERSION,
        base=base,
        base_model_path=init_path,
        lr=p1_run.lr,
        num_train_steps=steps,
        data=ArtifactDatasetSpec(
            slug=f"p1-{p1_run.key}",
            artifact=rows,
            train_glob=f"{RUN_ROWS_DIR}/*.jsonl.gz",
            weight=1.0,
        ),
    )
    trained = sft_step(spec, ResourceConfig.with_tpu(placement.sft_tpu, regions=[placement.region]))
    exported = export_step(p1_run, key, placement, trained, init_path)
    return eval_step(
        f"{P1_PREFIX}/evals/{base.value}/{key}",
        RUN_VERSION,
        base,
        lambda ctx: ctx.artifact_path(exported),
        placement,
        probe=data,
        num_items=eval_items,
        deps=(exported, data),
    )


def run_eval(p1_run: Run, placement: Placement, data: ArtifactStep, rows: ArtifactStep, num_rows: int) -> ArtifactStep:
    """One epoch on ``rows`` (``num_rows`` rows under ``rows/``), export, eval on every item; returns the eval step.

    :mod:`p1_distill` builds its students' rows itself and calls this with them.
    """
    return train_export_eval(p1_run, p1_run.key, placement, data, rows, num_train_steps(num_rows), None)


def smoke_run_eval(p1_run: Run, placement: Placement, data: ArtifactStep, rows: ArtifactStep) -> ArtifactStep:
    """The run's recipe for :data:`TRAIN_SMOKE_STEPS` steps (schedule over those steps), export, eval on 50 items."""
    key = f"{p1_run.key}-smoke{TRAIN_SMOKE_STEPS}"
    return train_export_eval(p1_run, key, placement, data, rows, TRAIN_SMOKE_STEPS, TRAIN_SMOKE_EVAL_ITEMS)


def build_graph(
    stage: Stage,
    placement: Placement,
    texts: tuple[Text, ...],
    doses: tuple[int, ...],
    lrs: tuple[LearningRate, ...],
    seeds: tuple[int, ...],
    base: BaseModel,
) -> list[ArtifactStep]:
    if stage == Stage.SMOKE:
        return [clean_eval(placement, SMOKE_ITEMS, "smoke", base)]
    if stage == Stage.AUDIT:
        return [clean_eval(placement, AUDIT_ITEMS, "audit", base)]
    clean = clean_eval(placement, None, "evals", base)
    if stage == Stage.CLEAN:
        return [clean]
    data = data_step(placement, clean, base)
    if stage == Stage.DATA:
        return [data]
    # Higher doses first: they decide the gates (experiment_plan.md §P1).
    # A dose-0 run trains on the filler alone, so it has no half: only its half-A key is built.
    runs = [
        Run(text, dose, half, lr, seed, base)
        for seed in seeds
        for lr in lrs
        for dose in sorted(doses, reverse=True)
        for text in texts
        for half in (Half if dose else (Half.A,))
    ]
    if stage == Stage.ROWS:
        return [run_rows_step(p1_run, placement, data) for p1_run in runs]
    if stage == Stage.TRAIN_SMOKE:
        return [smoke_run_eval(r, placement, data, run_rows_step(r, placement, data)) for r in runs if r.half == Half.A]
    return [
        run_eval(p1_run, placement, data, run_rows_step(p1_run, placement, data), p1_run.num_rows) for p1_run in runs
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", required=True, choices=sorted(PLACEMENTS), help="Must match the driver's region.")
    parser.add_argument("--stage", type=Stage, choices=tuple(Stage), required=True)
    parser.add_argument("--base", type=BaseModel, choices=tuple(BaseModel), required=True)
    parser.add_argument("--texts", type=Text, choices=TEST_ITEM_TEXTS, nargs="+", default=list(TEST_ITEM_TEXTS))
    parser.add_argument("--doses", type=int, choices=DOSES, nargs="+", default=[max(DOSES)])
    parser.add_argument("--lrs", type=LearningRate, choices=tuple(LearningRate), nargs="+", required=True)
    parser.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", required=True, help="Data seeds (0 = original).")
    parser.add_argument("--max-concurrent", type=int, default=MAX_CONCURRENT_STEPS)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    placement = PLACEMENTS[args.region]
    handles = build_graph(
        args.stage, placement, tuple(args.texts), tuple(args.doses), tuple(args.lrs), tuple(args.seeds), args.base
    )
    check_paths(handles, placement)
    check_base_staged(args.base, placement)
    if args.dry_run:
        return
    run(*handles, max_concurrent=args.max_concurrent)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
