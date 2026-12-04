# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""MMLU-Pro variant decodes of OLMo 3 on several one-chip vLLM servers of one TPU VM (O3, Phase 3 on P-O).

OLMo 3 serves on one chip only, so an ordinary OLMo eval (:func:`variant_eval.variant_eval` through an inference
worker) holds a whole v5p-8 and uses one of its four chips. Here the step runs on the TPU VM and starts the math
agent's :func:`olmo3_replicas.local_replicas` (one server per chip, OLMo's serving fixes; outputs match one chip). Each server gets its own share of the requests through its own thread pool, so at
most ``per_server_in_flight`` requests are in flight per server (≤ 64 keeps OLMo's samples uncorrupted). Rows, prompts, grading and output shards are :mod:`variant_eval`'s, so a shard decoded here reads like one
decoded there.
"""

import dataclasses
import json
import logging
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import fsspec

from experiments.contamination_resistance.chat_eval import completion_stats, load_tokenizer_serialized
from experiments.contamination_resistance.jsonl import read_jsonl_gz, write_jsonl_gz
from experiments.contamination_resistance.olmo3_replicas import Replicas, local_replicas
from experiments.contamination_resistance.variant_eval import (
    VariantEvalConfig,
    decode_row,
    merge_requests,
    messages_of,
    renderer,
    request_sizes,
)

logger = logging.getLogger(__name__)

WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".gguf")


def staged_template(template_path: str, local_dir: str) -> str:
    """The base model's files other than weights (tokenizer, chat template, configs) copied to ``local_dir`` once.

    Given the remote path, every replica's vLLM fetches the tokenizer itself at start-up; two OLMo steps failed reading
    a half-written ``tokenizer.json`` ("EOF while parsing a string", mmlu logbook 2026-12-02 06:55). The copy has the
    same bytes, so outputs do not change.
    """
    fs, root = fsspec.core.url_to_fs(template_path)
    for path in fs.ls(root, detail=False):
        name = os.path.basename(path.rstrip("/"))
        if name.endswith(WEIGHT_SUFFIXES) or fs.isdir(path):
            continue
        fs.get(path, os.path.join(local_dir, name))
    with open(os.path.join(local_dir, "tokenizer.json")) as f:
        json.load(f)  # a truncated copy fails here, before any server starts
    return local_dir


@dataclass(frozen=True)
class ReplicaVariantConfig:
    replicas: Replicas
    eval: VariantEvalConfig  # its ``inference`` is not used: the servers run on this VM
    per_server_in_flight: int


def shard_path(output_path: str, decode_name: str, strategy: str) -> str:
    return os.path.join(output_path, "samples", decode_name, f"{strategy}.jsonl.gz")


def decode_on(endpoints: list, jobs: list[tuple], task, decode, max_tokens: int | None, per_server: int) -> list[dict]:
    """``jobs`` (prompt, row, samples) decoded with job i on server i mod n, ``per_server`` in flight per server."""
    shares = [list(range(i, len(jobs), len(endpoints))) for i in range(len(endpoints))]
    results: list[dict | None] = [None] * len(jobs)

    def run_share(server: int) -> None:
        endpoint = endpoints[server]
        with ThreadPoolExecutor(max_workers=per_server) as pool:
            parts = pool.map(
                lambda j: decode_row(endpoint, jobs[j][0], jobs[j][1], task, decode, max_tokens, jobs[j][2]),
                shares[server],
            )
            for j, part in zip(shares[server], parts, strict=True):
                results[j] = part

    with ThreadPoolExecutor(max_workers=len(endpoints)) as servers:
        list(servers.map(run_share, range(len(endpoints))))
    return results


def replica_variant_eval(config: ReplicaVariantConfig) -> None:
    """:func:`variant_eval.variant_eval` (decodes only: no probe, no partial-prompt check) on local replicas."""
    ev = config.eval
    if ev.probe_path is not None or ev.partial_path is not None:
        raise ValueError("replica decodes do not run the probe or the partial-prompt check")
    tokenizer = load_tokenizer_serialized(ev.tokenizer_path)
    render = renderer(tokenizer, ev.chat_format)
    wanted = set(ev.item_ids) if ev.item_ids is not None else None
    rows: dict[str, list[dict]] = {}
    for file in ev.files:
        if file.strategy in rows:
            raise ValueError(f"two files write strategy {file.strategy}")
        valid = [r for r in read_jsonl_gz(file.path) if r["status"] == "ok"]
        keep = set(file.item_ids) if file.item_ids is not None else wanted
        rows[file.strategy] = [r for r in valid if keep is None or r["id"] in keep]
        logger.info("%s: %d valid rows of %d wanted", file.strategy, len(rows[file.strategy]), len(keep or valid))
    fs, _ = fsspec.core.url_to_fs(ev.output_path)
    pending = [
        (d, f) for d in ev.decodes for f in ev.files if not fs.exists(shard_path(ev.output_path, d.name, f.strategy))
    ]
    logger.info("pending shards: %s", [(d.name, f.strategy) for d, f in pending])
    if pending:
        first = ev.files[0]
        logger.info("rendered prompt:\n%s", tokenizer.decode(render(messages_of(first.task, rows[first.strategy][0]))))
        with (
            tempfile.TemporaryDirectory(prefix="olmo-template-") as local,
            local_replicas(
                dataclasses.replace(config.replicas, template_path=staged_template(config.replicas.template_path, local))
            ) as endpoints,
        ):
            for decode, file in pending:
                sizes = request_sizes(decode.num_samples, ev.samples_per_request)
                jobs = [(render(messages_of(file.task, r)), r, n) for r in rows[file.strategy] for n in sizes]
                parts = decode_on(endpoints, jobs, file.task, decode, ev.max_tokens, config.per_server_in_flight)
                out = [merge_requests(parts[i : i + len(sizes)]) for i in range(0, len(parts), len(sizes))]
                write_jsonl_gz(shard_path(ev.output_path, decode.name, file.strategy), out)
                logger.info(
                    "%s/%s: wrote %d rows %s", decode.name, file.strategy, len(out), json.dumps(completion_stats(out))
                )
    summary = {}
    for decode in ev.decodes:
        for file in ev.files:
            out = read_jsonl_gz(shard_path(ev.output_path, decode.name, file.strategy))
            if out:
                summary[f"{decode.name}/{file.strategy}"] = completion_stats(out)
    with fsspec.open(os.path.join(ev.output_path, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("summary: %s", json.dumps(summary, indent=2))
