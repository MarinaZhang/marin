# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Leaked rewritten benchmark (R-leak; round-2 plan, Optional and overnight item 7): does a published rewrite stay
resistant once it leaks too?

The contamination is the method's published rewrite: for every held-out item of half h with a valid rewrite by the
strict prompt ``m_strict`` with Claude Opus 5.5 (``rounds/m-r2-heldout/rewrites/.../variants/m_strict_claude.jsonl.gz``,
the method's GSM8K held-out benchmark), 4 copies of (rewritten question, the clean model's own solution). Dev items stay clean: only the
held-out split has these rewrites, and the held-out split is where rewrites are scored. Run h trains on the 24,000
seed-0 filler rows plus those rows, P1 recipe (LR 5e-6, 1 epoch), seed 0; the other half's run is its control. Keys
``rleak-x4-lr5e-6-{A,B}``. Rows are built as for the paraphrase leak (``p1_para.build_para_rows``).

\b
  ... iris job run ... -- python -m experiments.contamination_resistance.p1_rleak --stage run-rows
"""

import argparse
import logging
import os
from enum import StrEnum

from marin.execution.artifact import Artifact
from marin.execution.lazy import ArtifactStep, run
from marin.execution.remote import remote

from experiments.contamination_resistance.exp_gsm8k import PLACEMENTS, STEP_PREFIX, VERSION, check_paths, check_staged
from experiments.contamination_resistance.exp_p1 import P1_PREFIX, base_model_path, clean_eval, data_step, run_eval
from experiments.contamination_resistance.p1 import FILLER_ROWS, BaseModel, Half, LearningRate, Run, Text
from experiments.contamination_resistance.p1_para import DOSE, ParaRowsConfig, build_para_rows, half_paraphrases

logger = logging.getLogger(__name__)

REGION = "us-central1"
BASE = BaseModel.LLAMA31
LR = LearningRate.LR_5E6
SEED = 0
LEAKED_REWRITE = ("m-r2-heldout", "m_strict_claude")  # (round source, strategy): the method's published rewrite
# Version of the rows artifact: .1 held round 1's Qwen3-14B rewrites (built 2026-12-01 15:39, never trained on); the
# method lock (Claude Opus 5.5 rewriter) moved the leaked text to the method's own file.
ROWS_VERSION = "2026.11.18.2"


class Stage(StrEnum):
    RUN_ROWS = "run-rows"  # only the runs' training rows (CPU), to read them before the fine-tunes
    TRAIN = "train"


def rleak_run(half: Half) -> Run:
    return Run(Text.RLEAK, DOSE, half, LR, SEED, BASE)


def leaked_rewrite_path() -> str:
    source, strategy = LEAKED_REWRITE
    bucket = PLACEMENTS[REGION].bucket
    return os.path.join(bucket, STEP_PREFIX, "rounds", source, "rewrites", VERSION, "variants", f"{strategy}.jsonl.gz")


def run_rows_step(half: Half) -> tuple[ArtifactStep, ArtifactStep, int]:
    """A run's rows step, the P1 data step, and the run's row count."""
    placement = PLACEMENTS[REGION]
    p1_run = rleak_run(half)
    data = data_step(placement, clean_eval(placement, None, "evals", BASE), BASE)
    path = leaked_rewrite_path()
    covered = half_paraphrases(path, half)
    if not covered:
        raise ValueError(f"{path}: no valid rewrites for half {half.value}")
    num_rows = FILLER_ROWS + DOSE * len(covered)
    logger.info("%s: %d rewritten held-out items, %d rows", p1_run.key, len(covered), num_rows)
    rows = ArtifactStep(
        name=f"{P1_PREFIX}/train-data/{p1_run.key}",
        version=ROWS_VERSION,
        artifact_type=Artifact,
        run=remote(build_para_rows, resources=placement.cpu_resources),
        build_config=lambda ctx: ParaRowsConfig(
            data_path=ctx.artifact_path(data),
            paraphrases_path=path,
            run=p1_run,
            num_rows=num_rows,
            output_path=ctx.output_path,
        ),
        deps=(data,),
    )
    return rows, data, num_rows


def build_graph(stage: Stage) -> list[ArtifactStep]:
    if stage == Stage.RUN_ROWS:
        return [run_rows_step(half)[0] for half in Half]
    steps = []
    for half in Half:
        rows, data, num_rows = run_rows_step(half)
        steps.append(run_eval(rleak_run(half), PLACEMENTS[REGION], data, rows, num_rows))
    return steps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Stage, choices=tuple(Stage), required=True)
    parser.add_argument("--max-concurrent", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    placement = PLACEMENTS[REGION]
    handles = build_graph(args.stage)
    check_paths(handles, placement)
    check_staged(base_model_path(BASE, placement))
    if args.dry_run:
        return
    run(*handles, max_concurrent=args.max_concurrent)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
