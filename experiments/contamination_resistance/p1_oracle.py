# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fresh-item oracle on the fidelity–resistance plane (paper plan 2026-11-29, E3).

Each test item is replaced by a GSM8K *train* item matched on the clean model's difficulty. No contaminated run of
the test halves trained on a train item (C1–C3; the distillation students C4a/C4b did, so the oracle is not used
on them), so the oracle removes all contamination gain by construction while keeping each item's difficulty as
closely as a fresh item can: the reference point a rewrite would reach if it produced a new, equally hard item.

Steps, under ``gs://marin-us-central1/marinazh-scratch/contamination_resistance/gsm8k/``:

- ``p1/oracle/clean-train-pool/2026.11.29``: the clean model's T 0.7 k 16 decode of the first
  :data:`POOL_ITEMS` train questions in the P1 prompt (:func:`p1_distill.train_decode`).
- ``rounds/p1-oracle/rewrites/2026.11.18``: ``variants/fresh_oracle.jsonl.gz``, one row per test item, so that
  ``p1_rounds --reuse p1-oracle:fresh_oracle`` decodes it like any rewrite. Matching runs per split (dev-mb330,
  dev2, held-out), without replacement inside a split: items in increasing order of clean accuracy (the P1 clean
  eval, k 16; hard items have the fewest candidates) each take the unused pool item nearest in clean accuracy,
  ties broken by a seeded shuffle of the pool.

\b
  uv run --no-sync iris --cluster=marin job run --no-wait --no-preemptible --priority interactive --cpu 1 \\
    --memory 4G --enable-extra-resources --region us-central1 --extra cpu --job-name cr-g-oracle -- \\
    python -m experiments.contamination_resistance.p1_oracle
"""

import argparse
import json
import logging
import os
import random
from dataclasses import dataclass

import fsspec
import numpy as np
from marin.execution.artifact import Artifact
from marin.execution.lazy import ArtifactStep, run
from marin.execution.remote import remote

from experiments.contamination_resistance.exp_gsm8k import PLACEMENTS, STEP_PREFIX, VERSION, check_paths, check_staged
from experiments.contamination_resistance.exp_p1 import (
    CONCURRENT_REQUESTS,
    P1_PREFIX,
    base_model_path,
    clean_eval,
    serving,
)
from experiments.contamination_resistance.jsonl import read_jsonl_gz, write_jsonl_gz
from experiments.contamination_resistance.p1 import BaseModel
from experiments.contamination_resistance.p1_distill import DISTILL_VERSION, TrainDecodeConfig, train_decode
from experiments.contamination_resistance.sampling import Decode
from experiments.contamination_resistance.splits import Split, split_item_ids

logger = logging.getLogger(__name__)

REGION = "us-central1"
BASE = BaseModel.LLAMA31  # the clean model whose difficulty the oracle matches
POOL_ITEMS = 2000
POOL_DECODE = Decode("t0.7-k16", 16, 0.7)
STRATEGY = "fresh_oracle"
MATCH_SEED = 0
STATUS_OK = "ok"


def p_correct(row: dict) -> float:
    return float(np.mean([c["correct"] for c in row["completions"]]))


def match(test_p: dict[str, float], pool_p: dict[str, float], seed: int) -> dict[str, str]:
    """Test id -> pool id, without replacement, hardest test items first, nearest clean accuracy."""
    if len(pool_p) < len(test_p):
        raise ValueError(f"pool of {len(pool_p)} for {len(test_p)} items")
    pool = list(pool_p)
    random.Random(seed).shuffle(pool)
    available = dict.fromkeys(pool)  # insertion order is the tie-break order
    chosen = {}
    for test_id in sorted(test_p, key=lambda i: (test_p[i], i)):
        best = min(available, key=lambda j: abs(pool_p[j] - test_p[test_id]))
        chosen[test_id] = best
        del available[best]
    return chosen


@dataclass(frozen=True)
class OracleConfig:
    clean_eval_path: str  # the P1 clean eval (test items)
    pool_path: str  # the clean decode of the train pool
    output_path: str


def build_oracle(config: OracleConfig) -> None:
    """``variants/fresh_oracle.jsonl.gz`` for every test item, plus matching stats per split."""
    test_rows = read_jsonl_gz(os.path.join(config.clean_eval_path, "samples", f"{POOL_DECODE.name}.jsonl.gz"))
    test_p = {r["id"]: p_correct(r) for r in test_rows}
    pool_rows = {r["id"]: r for r in read_jsonl_gz(os.path.join(config.pool_path, "samples.jsonl.gz"))}
    pool_p = {i: p_correct(r) for i, r in pool_rows.items()}
    variants, stats = [], {}
    for split in Split:
        ids = split_item_ids(split)
        chosen = match({i: test_p[i] for i in ids}, pool_p, MATCH_SEED)
        gaps = [abs(pool_p[chosen[i]] - test_p[i]) for i in ids]
        stats[split.value] = {
            "num_items": len(ids),
            "mean_abs_gap": float(np.mean(gaps)),
            "max_abs_gap": float(np.max(gaps)),
            "mean_p_test": float(np.mean([test_p[i] for i in ids])),
            "mean_p_fresh": float(np.mean([pool_p[chosen[i]] for i in ids])),
        }
        for i in ids:
            source = pool_rows[chosen[i]]
            variants.append(
                {
                    "id": i,
                    "strategy": STRATEGY,
                    "question": source["question"],
                    "answer": source["answer"],
                    "status": STATUS_OK,
                    "split": split.value,
                    "source_id": source["id"],
                    "p_clean_test": test_p[i],
                    "p_clean_fresh": pool_p[chosen[i]],
                }
            )
    if len({v["id"] for v in variants}) != len(variants):
        raise ValueError("a test item appears in two splits")
    write_jsonl_gz(os.path.join(config.output_path, "variants", f"{STRATEGY}.jsonl.gz"), variants)
    with fsspec.open(os.path.join(config.output_path, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    logger.info("oracle matching: %s", json.dumps(stats, indent=2))


def build_graph() -> list[ArtifactStep]:
    placement = PLACEMENTS[REGION]
    clean = clean_eval(placement, None, "evals", BASE)
    pool = ArtifactStep(
        name=f"{P1_PREFIX}/oracle/clean-train-pool",
        version=DISTILL_VERSION,
        artifact_type=Artifact,
        run=train_decode,
        build_config=lambda ctx: TrainDecodeConfig(
            inference=serving(BASE, base_model_path(BASE, placement), placement),
            tokenizer_path=base_model_path(BASE, placement),
            base=BASE,
            decode=POOL_DECODE,
            num_items=POOL_ITEMS,
            concurrent_requests=CONCURRENT_REQUESTS,
            output_path=ctx.output_path,
        ),
        deps=(),
    )
    oracle = ArtifactStep(
        name=f"{STEP_PREFIX}/rounds/p1-oracle/rewrites",
        version=VERSION,  # p1_rounds reads round sources at rounds/{source}/rewrites/{VERSION}
        artifact_type=Artifact,
        run=remote(build_oracle, resources=placement.cpu_resources),
        build_config=lambda ctx: OracleConfig(
            clean_eval_path=ctx.artifact_path(clean),
            pool_path=ctx.artifact_path(pool),
            output_path=ctx.output_path,
        ),
        deps=(clean, pool),
    )
    return [oracle]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    placement = PLACEMENTS[REGION]
    handles = build_graph()
    check_paths(handles, placement)
    check_staged(base_model_path(BASE, placement))
    if args.dry_run:
        return
    run(*handles, max_concurrent=1)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
