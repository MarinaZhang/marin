# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage the Hugging Face checkpoints the MATH-500 track needs under ``marinazh-scratch/models/`` in us-central1.

Each model is pinned to a commit (resolved 2026-11-29) and written once to
``{MODELS_PREFIX}/{name}/``; a path that already holds ``config.json`` is skipped, never overwritten.
Qwen2.5-7B-Instruct and Qwen3-8B are already in the shared ``gs://marin-us-central1/models/``
folder at the same commits (:data:`SHARED`), so they are not copied.

\b
  uv run --no-sync iris --cluster=marin job run --no-wait --no-preemptible --priority interactive --cpu 1 \\
    --memory 4G --region us-central1 --job-name cr-m-stage -- \\
    python -m experiments.contamination_resistance.stage_models --models olmo-3-7b-instruct
"""

import argparse
import logging
import os
from dataclasses import dataclass

import fsspec
from marin.datakit.download.huggingface import DownloadConfig, download_hf

logger = logging.getLogger(__name__)

MODELS_PREFIX = "gs://marin-us-central1/marinazh-scratch/models"


@dataclass(frozen=True)
class PinnedRepo:
    hf_repo: str
    revision: str


STAGED = {
    "olmo-3-7b-instruct": PinnedRepo("allenai/Olmo-3-7B-Instruct", "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc"),
    "qwen2.5-math-7b-instruct": PinnedRepo("Qwen/Qwen2.5-Math-7B-Instruct", "ef9926d75ab1d54532f6a30dd5e760355eb9aa4d"),
    "qwen2.5-math-7b": PinnedRepo("Qwen/Qwen2.5-Math-7B", "b101308fe89651ea5ce025f25317fea6fc07e96e"),
}
SHARED = {
    "qwen2.5-7b-instruct": (
        "gs://marin-us-central1/models/Qwen--Qwen2-5-7B-Instruct--a09a35458c702b33eeacc393d103063234e8bc28"
    ),
    "qwen3-8b": "gs://marin-us-central1/models/Qwen--Qwen3-8B--b968826d9c46dd6066d109eabc6255188de91218",
    "qwen2.5-7b": "gs://marin-us-central1/models/Qwen--Qwen2.5-7B--d149729398750b98c0af14eb82c78cfe92750796-complete",
    "llama-3.1-8b": "gs://marin-us-central1/models/meta-llama--Llama-3-1-8B--d04e592",
}


def staged_path(name: str) -> str:
    """Where a model of :data:`STAGED` or :data:`SHARED` lives in us-central1."""
    if name in SHARED:
        return SHARED[name]
    return f"{MODELS_PREFIX}/{name}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=sorted(STAGED), required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    fs = fsspec.filesystem("gs")
    for name in args.models:
        pinned = STAGED[name]
        destination = staged_path(name)
        assert destination.startswith(f"{MODELS_PREFIX}/"), destination
        exists = fs.exists(os.path.join(destination, "config.json"))
        logger.info("%s@%s -> %s (exists: %s)", pinned.hf_repo, pinned.revision, destination, exists)
        if args.dry_run or exists:
            continue
        download_hf(
            DownloadConfig(
                hf_dataset_id=pinned.hf_repo,
                revision=pinned.revision,
                gcs_output_path=destination,
                wait_for_completion=True,
                hf_repo_type_prefix="",
            )
        )
        logger.info("staged %s: %s", name, sorted(os.path.basename(p) for p in fs.ls(destination)))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
