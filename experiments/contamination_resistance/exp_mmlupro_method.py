# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Decode method rewrites of MMLU-Pro (:mod:`mmlupro_method` variant files) on a pair's clean model and both runs.

One eval step per model and batch, under ``…/mmlupro/method/evals/`` (Llama pairs) or
``…/mmlupro/olmo3-7b-instruct/method/evals/`` (P-O as the O3 round: T 0.7 × 8 as n = 1 requests, 4,096 tokens); scored by
``mmlupro_analysis.method_tables``. Llama decodes as P1-MMLU (greedy + T 0.7 × 16, ≤ 2,048 tokens).

\b
  python -m experiments.contamination_resistance.exp_mmlupro_method --family llama --batch m-r2-a --split choose \\
      --variants combined_v1=gs://…/method/combined_v1/choose/2026.12.01/variants
"""

import argparse
import dataclasses
import json
import logging
import os

import fsspec
from marin.execution.lazy import ArtifactStep, StepContext, run

from experiments.contamination_resistance import mmlupro
from experiments.contamination_resistance.exp_gsm8k import BASE_MODEL_DIR, BASE_MODEL_KEY, PLACEMENTS, check_staged
from experiments.contamination_resistance.exp_mmlupro import PAIR, REGION, TRACK_PREFIX, check_paths, eval_step
from experiments.contamination_resistance.exp_mmlupro_olmo import (
    OLMO_PREFIX,
    R2_SAMPLES_PER_REQUEST,
    R2_VERSION,
    ROUND_DECODES,
    SENS_MAX_TOKENS,
)
from experiments.contamination_resistance.exp_mmlupro_olmo import eval_step as olmo_eval_step
from experiments.contamination_resistance.mmlupro_analysis import OLMO_PAIR_DIRS, Family
from experiments.contamination_resistance.olmo3 import OLMO3_PATH
from experiments.contamination_resistance.variant_eval import ChatFormat, Task, VariantFile

logger = logging.getLogger(__name__)

P1_VERSION = "2026.11.29"
FAMILIES = (Family.LLAMA, Family.D2, Family.OLMO_R2, Family.S1, Family.D2S1, Family.S2, Family.D2S2, *OLMO_PAIR_DIRS)
OLMO_FAMILIES = (Family.OLMO_R2, *OLMO_PAIR_DIRS)  # O3's decode protocol; clean = clean OLMo
# The seed replicates of P1-MMLU (exp_mmlupro_seed): family and run key per data seed.
SEED_FAMILIES = {1: Family.S1, 2: Family.S2}


def seed_pair(seed: int) -> str:
    return f"{PAIR}-s{seed}"


RUN_DIRS = {
    Family.LLAMA: (f"{TRACK_PREFIX}/p1/hf/{BASE_MODEL_KEY}/{PAIR}", P1_VERSION),
    Family.D2: (f"{TRACK_PREFIX}/d2/hf/{BASE_MODEL_KEY}/leaked-x4", R2_VERSION),
    Family.OLMO_R2: (f"{OLMO_PREFIX}/p1/hf/{PAIR}", P1_VERSION),
    Family.S1: (f"{TRACK_PREFIX}/s1/hf/{BASE_MODEL_KEY}/{seed_pair(1)}", R2_VERSION),
    Family.D2S1: (f"{TRACK_PREFIX}/d2s1/hf/{BASE_MODEL_KEY}/leaked-x4-s1", R2_VERSION),
    Family.S2: (f"{TRACK_PREFIX}/s2/hf/{BASE_MODEL_KEY}/{seed_pair(2)}", R2_VERSION),
    Family.D2S2: (f"{TRACK_PREFIX}/d2s2/hf/{BASE_MODEL_KEY}/leaked-x4-s2", R2_VERSION),
    Family.OLMO_D2: (f"{OLMO_PREFIX}/d2/hf/leaked-x4", R2_VERSION),  # exp_mmlupro_olmo_distill
    Family.OLMO_S1: (f"{OLMO_PREFIX}/s1/hf/{seed_pair(1)}", R2_VERSION),  # exp_mmlupro_olmo_seed
}
RUN_KEYS = {
    Family.LLAMA: PAIR,
    Family.D2: "leaked-x4",
    Family.OLMO_R2: PAIR,
    Family.S1: seed_pair(1),
    Family.D2S1: "leaked-x4-s1",
    Family.S2: seed_pair(2),
    Family.D2S2: "leaked-x4-s2",
    Family.OLMO_D2: "leaked-x4",
    Family.OLMO_S1: seed_pair(1),
}


def bucket() -> str:
    return PLACEMENTS[REGION].bucket


def split_ids(split: mmlupro.Split) -> tuple[str, ...]:
    with fsspec.open(f"{bucket()}/{TRACK_PREFIX}/subset/{P1_VERSION}/subset.json") as f:
        return tuple(mmlupro.split_ids(json.load(f)["categories"])[split])


def model_path(family: Family, model: str) -> str:
    if model == "clean":
        return OLMO3_PATH if family in OLMO_FAMILIES else PLACEMENTS[REGION].staged(BASE_MODEL_DIR)
    directory, version = RUN_DIRS[family]
    return f"{bucket()}/{directory}-{model}/{version}"


def step_name(family: Family, model: str, batch: str) -> str:
    key = "clean" if model == "clean" else f"{RUN_KEYS[family]}-{model}"
    if family == Family.OLMO_R2 or (family in OLMO_PAIR_DIRS and model == "clean"):
        return f"{OLMO_PREFIX}/method/evals/{key}/{batch}"
    if family in OLMO_PAIR_DIRS:
        return f"{OLMO_PREFIX}/method/evals/{OLMO_PAIR_DIRS[family]}/{key}/{batch}"
    prefix = (
        f"{family.value}/"
        if family in (Family.D2, Family.S1, Family.D2S1, Family.S2, Family.D2S2) and model != "clean"
        else ""
    )
    return f"{TRACK_PREFIX}/method/evals/{BASE_MODEL_KEY}/{prefix}{key}/{batch}"


def method_step(
    family: Family, model: str, batch: str, variants: dict[str, str], ids: tuple[str, ...], replicas: int | None = None
) -> ArtifactStep:
    def files(ctx: StepContext) -> tuple[VariantFile, ...]:
        return tuple(
            VariantFile(os.path.join(d, f"{name}.jsonl.gz"), name, Task.MMLUPRO) for name, d in variants.items()
        )

    path = model_path(family, model)
    if family in OLMO_FAMILIES:
        return olmo_eval_step(
            step_name(family, model, batch),
            lambda ctx: path,
            files,
            ROUND_DECODES,
            (),
            max_tokens=SENS_MAX_TOKENS,
            samples_per_request=R2_SAMPLES_PER_REQUEST,
            item_ids=ids,
            version=R2_VERSION,
            replicas=replicas,
        )
    step = eval_step(
        step_name(family, model, batch),
        lambda ctx: path,
        PLACEMENTS[REGION].staged(BASE_MODEL_DIR),
        ChatFormat.LLAMA31_TRAIN,
        files,
        ids,
        (),
    )
    return dataclasses.replace(step, version=R2_VERSION)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", type=Family, choices=FAMILIES, required=True)
    parser.add_argument("--batch", required=True, help="a name for this set of variants, e.g. m-r2-a")
    parser.add_argument("--split", type=mmlupro.Split, choices=tuple(mmlupro.Split), required=True)
    parser.add_argument("--variants", nargs="+", required=True, help="name=variants_dir (gs://…/variants)")
    parser.add_argument("--models", nargs="+", default=["clean", "A", "B"], choices=["clean", "A", "B"])
    parser.add_argument("--max-concurrent", type=int, default=3)
    parser.add_argument(
        "--replicas", type=int, default=None, help="olmo-r2 only: one-chip replicas per eval VM (mmlupro_replicas)"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.replicas and args.family not in OLMO_FAMILIES:
        raise ValueError("--replicas applies to the OLMo families only")
    variants = dict(v.split("=", 1) for v in args.variants)
    ids = split_ids(args.split)
    handles = [method_step(args.family, m, args.batch, variants, ids, args.replicas) for m in args.models]
    check_paths(handles)
    for model in args.models:
        if model != "clean":
            check_staged(model_path(args.family, model))
    if args.dry_run:
        return
    run(*handles, max_concurrent=args.max_concurrent)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
