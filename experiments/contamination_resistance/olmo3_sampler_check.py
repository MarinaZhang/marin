# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Is the corruption in OLMo-3-7B-Instruct's TPU vLLM samples a sampler bug, and which settings avoid it?

A quarter of OLMo's T 0.7 samples contain a token emitted twice in a row ("the the") or token id 0 (``!``) glued
into a word; greedy replies and other families' samples do not. This serves OLMo exactly as the MATH-500 evals do
(:func:`exp_math500.serving`: one chip, RPA patch, tools-safe template), samples the same problems under several
settings, and writes per-setting corruption rates plus, for the setting with ``logprobs``, the served model's own
log-probability of each corrupted token (a token the model gives ~0 probability cannot be sampled at T 0.7 by a
correct sampler).

\b
  iris job run ... -- python -m experiments.contamination_resistance.olmo3_sampler_check --out gs://.../olmo-sampler
"""

import argparse
import json
import logging
import random
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import fsspec
from marin.inference.iris import remote_inference

from experiments.contamination_resistance.chat_eval import load_tokenizer_serialized
from experiments.contamination_resistance.exp_math500 import MODELS, serving
from experiments.contamination_resistance.math500 import load_problems
from experiments.contamination_resistance.math500_eval import render
from experiments.contamination_resistance.p1 import prompt_messages
from experiments.contamination_resistance.sampling import completion_request

logger = logging.getLogger(__name__)

MODEL_KEY = "olmo3-7b-instruct"
NUM_PROBLEMS = 64
SEED = 0
MAX_TOKENS = 1024
DOUBLED = re.compile(r"\b([A-Za-z]{2,})\s+\1\b")
BANG = re.compile(r"[a-z]![a-z]")


@dataclass(frozen=True)
class Setting:
    name: str
    n: int  # samples per request
    requests: int  # requests per problem
    temperature: float
    top_p: float = 1.0
    top_k: int = -1
    logprobs: bool = False


SETTINGS = (
    Setting("n8-t0.7", 8, 1, 0.7),
    Setting("n1x8-t0.7", 1, 8, 0.7),
    Setting("n8-t0.7-topp0.95", 8, 1, 0.7, top_p=0.95),
    Setting("n8-t0.7-topk50", 8, 1, 0.7, top_k=50),
    Setting("n8-t1.0", 8, 1, 1.0),
    Setting("n8-t0.7-logprobs", 8, 1, 0.7, logprobs=True),
    Setting("greedy", 1, 1, 0.0),
)


def corrupted(text: str) -> bool:
    return bool(DOUBLED.search(text) or BANG.search(text))


def sample(base_url: str, model: str, prompt: list[int], setting: Setting) -> list[dict]:
    payload = {
        "model": model,
        "prompt": prompt,
        "n": setting.n,
        "temperature": setting.temperature,
        "top_p": setting.top_p,
        "max_tokens": MAX_TOKENS,
    }
    if setting.top_k > 0:
        payload["top_k"] = setting.top_k
    if setting.logprobs:
        payload["logprobs"] = 1
    out = []
    for _ in range(setting.requests):
        for choice in completion_request(base_url, payload)["choices"]:
            row = {"text": choice["text"]}
            if setting.logprobs:
                lp = choice["logprobs"]
                row["tokens"], row["token_logprobs"] = lp["tokens"], lp["token_logprobs"]
            out.append(row)
    return out


def suspicious_tokens(row: dict) -> list[dict]:
    """Positions where a token repeats the previous one or is ``!`` inside a word, with the served logprob."""
    tokens, lps = row["tokens"], row["token_logprobs"]
    hits = []
    for i in range(1, len(tokens)):
        repeat = tokens[i] == tokens[i - 1] and tokens[i].strip().isalpha() and len(tokens[i].strip()) > 1
        bang = tokens[i] == "!" and tokens[i - 1][-1:].isalpha() and i + 1 < len(tokens) and tokens[i + 1][:1].isalpha()
        if repeat or bang:
            hits.append({"kind": "repeat" if repeat else "bang", "token": tokens[i], "logprob": lps[i]})
    return hits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--concurrency", type=int, default=64)
    args = parser.parse_args()
    model = MODELS[MODEL_KEY]
    tokenizer = load_tokenizer_serialized(model.path)
    problems = random.Random(SEED).sample(load_problems(), NUM_PROBLEMS)
    prompts = [render(tokenizer, prompt_messages(p.problem), add_generation_prompt=True) for p in problems]
    results = {
        "model": model.path,
        "num_problems": NUM_PROBLEMS,
        "max_tokens": MAX_TOKENS,
        "problem_ids": [p.id for p in problems],
        "settings": {},
    }
    with remote_inference(serving(model.path, model, max_num_seqs=256)) as session:
        endpoint = session.model.endpoint
        for setting in SETTINGS:
            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                rows = [
                    r
                    for rs in pool.map(lambda p: sample(endpoint.base_url, endpoint.model, p, setting), prompts)
                    for r in rs
                ]
            entry = {
                "setting": setting.__dict__,
                "num_samples": len(rows),
                "corrupted_rate": sum(corrupted(r["text"]) for r in rows) / len(rows),
                "doubled_rate": sum(bool(DOUBLED.search(r["text"])) for r in rows) / len(rows),
                "bang_rate": sum(bool(BANG.search(r["text"])) for r in rows) / len(rows),
                "examples": [r["text"][:400] for r in rows if corrupted(r["text"])][:3],
            }
            if setting.logprobs:
                hits = [h for r in rows for h in suspicious_tokens(r)]
                entry["suspicious_tokens"] = hits[:200]
                entry["num_suspicious"] = len(hits)
                entry["num_tokens"] = sum(len(r["tokens"]) for r in rows)
            results["settings"][setting.name] = entry
            logger.info(
                "%s: corrupted %.3f (doubled %.3f, bang %.3f) of %d",
                setting.name,
                entry["corrupted_rate"],
                entry["doubled_rate"],
                entry["bang_rate"],
                len(rows),
            )
    with fsspec.open(f"{args.out}/results.json", "w") as f:
        json.dump(results, f, indent=2)
    logger.info("wrote %s/results.json", args.out)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
