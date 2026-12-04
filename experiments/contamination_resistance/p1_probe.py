# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Likelihood probe of the leaked Qwen3-14B answers under the leaked-prompt students (Fig. A4 for C4b and D2).

The P1 probe scores Llama's own solutions, which the leaked-prompt students never saw; their memorized text is
Qwen3-14B's answer to each test question of their half. This step serves one student and scores, for
:data:`ITEMS_PER_HALF` seeded test items of each half, the mean NLL of Qwen3-14B's kept answer (assistant span plus
``<|eot_id|>``, as :mod:`chat_eval`'s probe). The gap for half h = NLL under the other half's student − NLL under
half h's student. Output ``probe.jsonl.gz`` (rows ``set`` = ``qwen-A|qwen-B``, ``id``, ``nll``) under
``p1/probes/<base>/<run>/qwen-test/2026.12.01`` (the student's base: Llama 3.1 for C4b and D2, Marin 8B for
GSM8K-Marin-Leak×4).

\b
  ... iris job run ... -- python -m experiments.contamination_resistance.p1_probe --pairs leaked-x4-lr5e-6 leaked-x1-lr5e-6
"""

import argparse
import logging
import os
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from marin.execution.artifact import Artifact
from marin.execution.lazy import ArtifactStep, run
from marin.inference.config import RemoteInferenceConfig
from marin.inference.iris import remote_inference

from experiments.contamination_resistance.chat_eval import load_tokenizer_serialized, target_nll
from experiments.contamination_resistance.exp_gsm8k import PLACEMENTS, check_paths
from experiments.contamination_resistance.exp_p1 import CONCURRENT_REQUESTS, P1_PREFIX, base_model_path, serving
from experiments.contamination_resistance.jsonl import read_jsonl_gz, write_jsonl_gz
from experiments.contamination_resistance.p1 import (
    RUN_VERSION,
    BaseModel,
    Half,
    Run,
    conversation,
    half_ids,
    pair_runs,
    render,
)
from experiments.contamination_resistance.p1_distill import Split, kept, qwen_step
from experiments.contamination_resistance.sampling import completion_request

logger = logging.getLogger(__name__)

REGION = "us-central1"
VERSION = "2026.12.01"
ITEMS_PER_HALF = 64
SEED = 0


@dataclass(frozen=True)
class ProbeConfig:
    inference: RemoteInferenceConfig
    tokenizer_path: str
    base: BaseModel  # the student's base: its chat template renders the probe texts
    leaked_path: str  # Qwen3-14B's test decode (samples.jsonl.gz)
    output_path: str


def probe_rows(leaked_path: str) -> list[dict]:
    """``ITEMS_PER_HALF`` items per half (seeded), each with Qwen3-14B's kept answer as the assistant turn."""
    answers = {r["id"]: r for r in kept(read_jsonl_gz(leaked_path))}
    rng = random.Random(SEED)
    rows = []
    for half in Half:
        ids = sorted(i for i in half_ids()[half] if i in answers)
        for item_id in sorted(rng.sample(ids, ITEMS_PER_HALF)):
            r = answers[item_id]
            rows.append(
                {"set": f"qwen-{half.value}", "id": item_id, **conversation(r["question"], r["completions"][0]["text"])}
            )
    return rows


def probe(config: ProbeConfig) -> None:
    tokenizer = load_tokenizer_serialized(config.tokenizer_path)
    rows = probe_rows(config.leaked_path)
    base = config.base
    with remote_inference(config.inference) as session:
        endpoint = session.model.endpoint

        def score(row: dict) -> dict:
            full = render(tokenizer, row["messages"], add_generation_prompt=False, base=base)
            prefix = render(tokenizer, row["messages"][:-1], add_generation_prompt=True, base=base)
            payload = {
                "model": endpoint.model,
                "prompt": full,
                "max_tokens": 1,
                "temperature": 0.0,
                "prompt_logprobs": 0,
            }
            scored = completion_request(endpoint.base_url, payload)["choices"][0]
            return {"set": row["set"], "id": row["id"], "nll": target_nll(scored["prompt_logprobs"], full, len(prefix))}

        with ThreadPoolExecutor(max_workers=CONCURRENT_REQUESTS) as pool:
            out = list(pool.map(score, rows))
    write_jsonl_gz(os.path.join(config.output_path, "probe.jsonl.gz"), out)
    logger.info("scored %d rows", len(out))


def probe_step(p1_run: Run) -> ArtifactStep:
    placement = PLACEMENTS[REGION]
    base, run_key = p1_run.base, p1_run.key
    model_path = f"{placement.bucket}/{P1_PREFIX}/hf/{base.value}/{run_key}/{RUN_VERSION}"
    leaked = qwen_step(Split.TEST, None)
    return ArtifactStep(
        name=f"{P1_PREFIX}/probes/{base.value}/{run_key}/qwen-test",
        version=VERSION,
        artifact_type=Artifact,
        run=probe,
        build_config=lambda ctx: ProbeConfig(
            inference=serving(base, model_path, placement),
            tokenizer_path=base_model_path(base, placement),
            base=base,
            leaked_path=os.path.join(ctx.artifact_path(leaked), "samples.jsonl.gz"),
            output_path=ctx.output_path,
        ),
        deps=(leaked,),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", nargs="+", required=True)
    parser.add_argument("--max-concurrent", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    handles = [probe_step(r) for pair in args.pairs for r in pair_runs(pair)]
    check_paths(handles, PLACEMENTS[REGION])
    if args.dry_run:
        return
    run(*handles, max_concurrent=args.max_concurrent)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
