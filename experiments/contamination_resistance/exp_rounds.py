# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One round of the prompting-only improvement loop on GSM8K (plan section 4).

Graph, under ``gs://marin-<region>/marinazh-scratch/contamination_resistance/gsm8k/rounds/{round}-{half}/``:

- ``rewrites``: Qwen3-14B served on TPU vLLM writes each strategy's variants on the round's half of
  the test ids, checks them programmatically, and validates them in thinking mode
  (:mod:`rewrites`).
- ``evals/{model}``: the clean model and each setting's contaminated and control models decode the
  valid variants (the same :func:`exp_gsm8k.eval_step` as the baselines). The SFT steps are the
  baseline graph's, so they resolve to the cached checkpoints. Run a round in the region where those
  checkpoints were trained (``--region``, as in :mod:`exp_gsm8k`); their exports exist only there.

\b
Launch (CPU driver; it submits the vLLM sub-jobs):
  uv run --no-sync iris --cluster=marin job run --no-wait --priority interactive --cpu 2 --memory 8G \\
    --enable-extra-resources --region us-central1 --extra cpu --job-name cr-r1-dev -- \\
    python -m experiments.contamination_resistance.exp_rounds --region us-central1 --round r1 --half dev
Add ``--dry-run`` to print every step's output path without running.
"""

import argparse
import logging

from marin.execution.artifact import Artifact
from marin.execution.lazy import ArtifactStep, run

from experiments.contamination_resistance.contamination import Setting
from experiments.contamination_resistance.exp_gsm8k import (
    PLACEMENTS,
    STEP_PREFIX,
    VERSION,
    Placement,
    check_paths,
    check_staged,
    model_evals,
    served,
    variants_step,
)
from experiments.contamination_resistance.rewrites import STRATEGY_SPECS, RewriteRoundConfig, generate_round
from experiments.contamination_resistance.splits import Half, minibatch, split_ids, test_ids

logger = logging.getLogger(__name__)

REWRITER_DIR = "models/Qwen--Qwen3-14B--40c069824f4251a91eefaf281ebe4c544efd3e18"
REWRITER_MAX_MODEL_LEN = 8192
REWRITER_CONCURRENT_REQUESTS = 256  # per instance; each request carries n=2 or 3 sequences
# At vLLM's default of 256 sequences the rewriter used ~13% of the KV cache (2026-11-18, v5p-8).
REWRITER_MAX_NUM_SEQS = 512
CALIBRATION_STRATEGIES = ("original", "varbench_matched")
NUM_CALIBRATION_ITEMS = 200

# r1: GEPA seed instructions plus the two baselines the released data lacks (mimic, GSM-Symbolic).
ROUND_STRATEGIES = {
    "r1": ("reskin_iso", "reskin_matched", "nonce_matched", "inverse", "plus13", "mimic", "gsm_symbolic"),
    "r2": ("reskin_matched_v2", "reskin_iso_v2", "reskin_orig", "inverse_v2"),
    "r3": ("reskin_iso_v3", "reskin_reorder"),
    "r4": ("reskin_iso_v4", "reskin_matched_v3"),
}


def rewrites_step(
    tag: str,
    strategies: tuple[str, ...],
    item_ids: tuple[str, ...],
    baseline: ArtifactStep,
    instances: int,
    placement: Placement,
) -> ArtifactStep:
    return ArtifactStep(
        name=f"{STEP_PREFIX}/rounds/{tag}/rewrites",
        version=VERSION,
        artifact_type=Artifact,
        run=generate_round,
        build_config=lambda ctx: RewriteRoundConfig(
            inference=served(
                placement.staged(REWRITER_DIR),
                instances,
                placement,
                REWRITER_MAX_MODEL_LEN,
                max_in_flight=REWRITER_CONCURRENT_REQUESTS,
                max_num_seqs=REWRITER_MAX_NUM_SEQS,
            ),
            baseline_variants_path=ctx.artifact_path(baseline),
            strategies=strategies,
            calibration_strategies=CALIBRATION_STRATEGIES,
            num_calibration_items=NUM_CALIBRATION_ITEMS,
            item_ids=item_ids,
            concurrent_requests=REWRITER_CONCURRENT_REQUESTS * instances,
            output_path=ctx.output_path,
        ),
        deps=(baseline,),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", required=True, help="Round tag, e.g. r1; names the step prefix.")
    parser.add_argument("--half", type=Half, choices=tuple(Half), required=True)
    parser.add_argument(
        "--strategies", nargs="+", choices=tuple(STRATEGY_SPECS), help="Defaults to the round's strategy list."
    )
    parser.add_argument("--settings", type=Setting, choices=tuple(Setting), nargs="*", default=[Setting.INTENSIVE])
    parser.add_argument("--region", required=True, choices=sorted(PLACEMENTS), help="Where the SFT models were trained.")
    parser.add_argument("--sft-tpu", default=None, help="Override the region's SFT TPU type.")
    parser.add_argument("--rewrite-instances", type=int, default=2)
    parser.add_argument("--minibatch", type=int, default=None, help="Use the half's fixed first N ids by hash rank.")
    parser.add_argument("--rewrites-only", action="store_true", help="Stop after the rewrites step.")
    parser.add_argument("--max-concurrent", type=int, default=None, help="Steps at once; defaults to all.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    placement = PLACEMENTS[args.region]
    strategies = tuple(args.strategies or ROUND_STRATEGIES[args.round])
    item_ids = split_ids(test_ids())[args.half]
    tag = f"{args.round}-{args.half.value}"
    if args.minibatch is not None:
        item_ids = minibatch(item_ids, args.minibatch)
        tag += f"-n{args.minibatch}"
    rewrites = rewrites_step(
        tag, strategies, tuple(item_ids), variants_step(placement), args.rewrite_instances, placement
    )
    handles = [rewrites]
    if not args.rewrites_only:
        handles += model_evals(
            f"{STEP_PREFIX}/rounds/{tag}/evals",
            rewrites,
            strategies,
            tuple(args.settings),
            placement,
            args.sft_tpu or placement.sft_tpu,
            include_clean=True,
        )
    check_paths(handles, placement)
    check_staged(placement.staged(REWRITER_DIR))
    if args.dry_run:
        return
    run(*handles, max_concurrent=args.max_concurrent or len(handles))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
