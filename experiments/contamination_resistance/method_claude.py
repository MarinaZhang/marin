# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Claude Opus 5.5 as the rewriter (round 2): the shared Claude call, the GSM8K dev2 comparison, the GSM8K held-out file.

Only the rewrite call changes: the same scaffold, instruction, reply format and programmatic checks
(``method_scorer.finalize_fixed``), the same Qwen3-14B thinking solver check, up to 3 attempts (drawn one after
another, the first valid one kept).

**Shared limits** for the whole Claude Opus 5.5 rewriter row (user, 2026-12-01 14:35): at most ``TOTAL_CALL_CAP`` calls
over every agent and at most ``GLOBAL_SLOTS`` ``claude -p`` processes at a time on the shared login job. ``claude_reply``
enforces both across processes: a call holds one of ``GLOBAL_SLOTS`` lock files in ``SLOT_DIR`` while it runs, and
reserves a line in ``SHARED_CALL_LOG`` before it starts (``kind: reserve``; a ``kind: done`` line with cost and
duration follows). Calls wait while the login job's anonymous memory is above ``MEMORY_LIMIT`` and raise above
``MEMORY_STOP``. Other agents call it directly with their own name and share::

    from experiments.contamination_resistance.method_claude import claude_reply
    reply = claude_reply(prompt, agent="math", agent_cap=800)  # None once the total or the agent's cap is spent

Modes:

\b
  # GSM8K dev2 (184 items: affected + 100), rewrites only; decoded by a p1_rounds batch round (gepa2c)
  uv run --no-sync python -m experiments.contamination_resistance.method_claude \\
      --spec m_strict=reorder:prompts/gepa/g-min1-seed-reorder/gepa-b1bd87f7cc66.txt
  # GSM8K held-out (659 items) into rewrite_split's variants format (``--smoke N``: first N items, cache only)
  uv run --no-sync python -m experiments.contamination_resistance.method_claude --heldout m_strict_claude \\
      --spec m_strict=reorder:prompts/gepa/g-min1-seed-reorder/gepa-b1bd87f7cc66.txt
"""

import argparse
import contextlib
import fcntl
import gzip
import hashlib
import json
import logging
import os
import random
import re
import subprocess
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fsspec
import requests

from experiments.contamination_resistance.gsm8k import Item, load_items
from experiments.contamination_resistance.method_scorer import (
    _FAILED_AT,
    CACHE_DIR,
    FAMILIES,
    Family,
    ItemSet,
    JsonlAppender,
    Rewrite,
    RunPaths,
    finalize_fixed,
    item_ids,
    least_loaded,
    live_rewriters,
    load_instruction,
    p1_eval_rows,
    rewrite_prompt,
    rewrite_stats,
    selection_gain,
    solver_check,
    through_outages,
)
from experiments.contamination_resistance.p1_reward import TAU
from experiments.contamination_resistance.splits import Split, split_item_ids

logger = logging.getLogger(__name__)

OPUS = "claude-opus-5-5"
SHARED = Path(__file__).parent / "logs"
SHARED_CALL_LOG = SHARED / "claude_rewriter_calls.jsonl"
SLOT_DIR = SHARED / "claude_slots"
AGENT_LOGS = str(Path(__file__).parent / "logs" / "{agent}")  # per-process Claude usage logs
TOTAL_CALL_CAP = 3000  # Claude Opus 5.5 rewriter calls across all processes
GLOBAL_SLOTS = 6  # claude -p calls at a time across all processes
GEPA_CAP = 1200  # gepa's share: 400 dev2 calls (13:47–14:31) + the GSM8K held-out rewrite
CONCURRENT_CALLS = 2  # claude -p calls at a time per process
ATTEMPTS = 3
NUM_UNAFFECTED = 100
MEMORY_LIMIT = 5.5e9  # anon bytes of the shared login job (planning-session rule, 2026-12-01 01:15)
MEMORY_STOP = 6.5e9  # plan §M-C: stop if the login job's memory passes 6.5 GB
TAG_PREFIX = "r2c-"
HELDOUT_OUT = (
    "gs://marin-us-central1/marinazh-scratch/contamination_resistance/gsm8k/rounds/m-r2-heldout/rewrites/2026.11.18"
)

_PROCESS_SLOTS = threading.BoundedSemaphore(CONCURRENT_CALLS)


def mc_ids() -> list[str]:
    ids = item_ids(ItemSet.DEV2)
    rows = p1_eval_rows()
    affected = {x for x in ids if selection_gain(rows, x) >= TAU}
    rest = sorted(x for x in ids if x not in affected)
    random.Random("method/r2/mc-fid").shuffle(rest)
    return sorted(affected | set(rest[:NUM_UNAFFECTED]))


def anon_bytes() -> int:
    cgroup = Path("/proc/self/cgroup").read_text().strip().split("::")[-1]
    cgroup = re.sub(r"/step_extern.*", "", cgroup)
    for line in (Path("/sys/fs/cgroup" + cgroup) / "memory.stat").read_text().splitlines():
        if line.startswith("anon "):
            return int(line.split()[1])
    raise RuntimeError("no anon line in memory.stat")


@contextlib.contextmanager
def global_slot() -> Iterator[None]:
    """Hold one of ``GLOBAL_SLOTS`` lock files (released by the kernel if the process dies)."""
    SLOT_DIR.mkdir(parents=True, exist_ok=True)
    while True:
        for i in range(GLOBAL_SLOTS):
            f = open(SLOT_DIR / f"slot{i}.lock", "w")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                f.close()
                continue
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
                f.close()
            return
        time.sleep(2)


def _append_locked(row: dict, agent: str | None = None, agent_cap: int = 0) -> bool:
    """Append ``row`` to the shared call log under its lock; with ``agent``, only if neither cap is spent."""
    with open(SHARED_CALL_LOG, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        if agent is not None:
            f.seek(0)
            reserved = [json.loads(line)["agent"] for line in f if '"reserve"' in line]
            if len(reserved) >= TOTAL_CALL_CAP or reserved.count(agent) >= agent_cap:
                return False
        f.write(json.dumps(row) + "\n")
        f.flush()
    return True


def log_usage(agent: str, cost: float | None) -> None:
    """A compact ``{"type":"result",...}`` line per ``claude -p`` call in the caller's logs folder, for cost accounting."""
    logs = Path(AGENT_LOGS.format(agent=agent.split("-")[0]))
    logs.mkdir(parents=True, exist_ok=True)
    with open(logs / "claude_rewriter_usage.jsonl", "a") as f:
        f.write(
            json.dumps({"type": "result", "total_cost_usd": cost or 0.0, "agent": agent}, separators=(",", ":")) + "\n"
        )


def calls_used(agent: str | None = None) -> int:
    if not SHARED_CALL_LOG.exists():
        return 0
    rows = [json.loads(line) for line in SHARED_CALL_LOG.read_text().splitlines() if '"reserve"' in line]
    return sum(agent is None or r["agent"] == agent for r in rows)


def claude_reply(prompt: str, agent: str, agent_cap: int) -> str | None:
    """One reply of Claude Opus 5.5 to ``prompt`` (no tools); None once the total or ``agent``'s call cap is spent.

    Errors (usage limits, timeouts) are retried with backoff 60 → 600 s; every try counts as a call.
    """
    delay = 60
    while True:
        if anon_bytes() > MEMORY_STOP:
            raise RuntimeError(f"login-job anon memory above {MEMORY_STOP / 1e9:.1f} GB: the Claude row stops")
        while anon_bytes() > MEMORY_LIMIT:
            logger.warning("login-job anon memory above %.1f GB; waiting", MEMORY_LIMIT / 1e9)
            time.sleep(60)
        with _PROCESS_SLOTS, global_slot():
            start = time.time()
            if not _append_locked(
                {"kind": "reserve", "agent": agent, "pid": os.getpid(), "time": start}, agent, agent_cap
            ):
                return None
            try:
                proc = subprocess.run(
                    ["claude", "-p", "--model", OPUS, "--tools", "", "--output-format", "json"],
                    input=prompt,
                    capture_output=True,
                    text=True,
                    timeout=900,
                    cwd=tempfile.gettempdir(),
                )
                out = json.loads(proc.stdout)
            except (json.JSONDecodeError, subprocess.TimeoutExpired) as err:
                out = {"is_error": True, "result": f"{type(err).__name__}: {str(err)[-300:]}"}
        log_usage(agent, out.get("total_cost_usd"))
        _append_locked(
            {
                "kind": "done",
                "agent": agent,
                "pid": os.getpid(),
                "time": time.time(),
                "seconds": round(time.time() - start),
                "is_error": bool(out.get("is_error")),
                "total_cost_usd": out.get("total_cost_usd"),
                "output_tokens": out.get("usage", {}).get("output_tokens"),
            }
        )
        if not out.get("is_error") and out.get("result"):
            return out["result"]
        logger.warning("Claude call failed (%s); retrying in %d s", str(out.get("result"))[:200], delay)
        time.sleep(delay)
        delay = min(delay * 2, 600)


def rewrite_once(solvers: list, k: int, instruction: str, family: Family, item: Item, attempt: int) -> Rewrite | None:
    reply = claude_reply(rewrite_prompt(instruction, family, item), "gepa", GEPA_CAP)
    if reply is None:
        return None
    rewrite = finalize_fixed(item, family, reply)
    rewrite.attempts = attempt
    if not rewrite.valid:
        return rewrite
    question, answer = rewrite.instances[0]

    def check() -> dict:
        with least_loaded(solvers, k + attempt) as endpoint:
            try:
                return solver_check(endpoint, question, lambda _: answer)
            except requests.RequestException:
                _FAILED_AT[endpoint.base_url] = time.time()
                raise

    rewrite.solver = through_outages(check, f"{item.id} solver")  # a server outage must not waste the Claude call
    if not rewrite.solver["valid"]:
        rewrite.status, rewrite.instances = "solver_rejected", []
    return rewrite


def rewrite_items(store: JsonlAppender, instruction: str, family: Family, items: list[Item], threads: int) -> None:
    """≤ 3 Claude attempts per item (within the caps) for the items not yet in ``store``; ``threads`` items at a time
    (the solver check, not the Claude call, bounds the rate when the Qwen servers are busy)."""
    done = store.done()
    solvers = live_rewriters()

    def job(k_item: tuple[int, Item]) -> None:
        k, item = k_item
        rewrite = None
        for attempt in range(1, ATTEMPTS + 1):
            drawn = rewrite_once(solvers, k, instruction, family, item, attempt)
            if drawn is None:  # call cap spent: keep what we have
                break
            rewrite = drawn
            if rewrite.valid:
                break
        if rewrite is not None:
            store.append(rewrite.__dict__)

    with ThreadPoolExecutor(max_workers=threads) as pool:
        list(pool.map(job, [(k, item) for k, item in enumerate(items) if item.id not in done]))


def run_dev2(name: str, instruction: str, family: Family, ids: list[str], threads: int) -> dict:
    """Claude rewrites of M-C's dev2 items into ``runs/dev2/r2c-<sha12>/rewrites.jsonl``."""
    tag = TAG_PREFIX + hashlib.sha256(instruction.encode()).hexdigest()[:12]
    paths = RunPaths.of(ItemSet.DEV2, tag)
    paths.root.mkdir(parents=True, exist_ok=True)
    meta = {
        "tag": tag,
        "name": name,
        "items": "dev2 affected + 100",
        "family": {"answer": family.answer.value, "grading": family.grading.value},
        "instruction": instruction,
        "words": len(instruction.split()),
        "sha256": hashlib.sha256(instruction.encode()).hexdigest(),
        "num_samples": 16,
        "attempts": ATTEMPTS,
        "rewriter": OPUS,
    }
    paths.meta.write_text(json.dumps(meta, indent=2))
    test = {item.id: item for item in load_items("test")}
    store = JsonlAppender(paths.rewrites)
    rewrite_items(store, instruction, family, [test[x] for x in ids], threads)
    rows = store.done()
    statuses = Counter(rows[x]["status"] for x in ids if x in rows)
    return {
        "name": name,
        "tag": tag,
        "items": len(ids),
        "statuses": dict(statuses),
        "coverage": statuses["ok"] / len(ids),
        "gepa_calls": calls_used("gepa"),
        "rewrites": rewrite_stats(ItemSet.DEV2, tag),
    }


def run_heldout(name: str, instruction: str, family: Family, smoke: int, threads: int) -> dict:
    """Claude rewrites of the GSM8K held-out split; writes ``{HELDOUT_OUT}/variants/{name}.jsonl.gz`` (rewrite_split's
    format: ``id``, ``question``, ``answer``, ``status``, ``attempts``) unless ``smoke``."""
    sha = hashlib.sha256(instruction.encode()).hexdigest()
    test = {item.id: item for item in load_items("test")}
    ids = split_item_ids(Split.HELDOUT)
    store = JsonlAppender(CACHE_DIR / "rewrite_split" / f"{name}-heldout-{sha[:12]}-a{ATTEMPTS}-claude.jsonl")
    rewrite_items(store, instruction, family, [test[x] for x in (ids[:smoke] if smoke else ids)], threads)
    rows = store.done()
    variants = []
    for x in ids[:smoke] if smoke else ids:
        r = rows.get(x)
        if r is None:  # the call cap ran out before this item was drawn
            variants.append({"id": x, "question": "", "answer": "", "status": "not_drawn", "attempts": 0})
            continue
        ok = r["status"] == "ok"
        variants.append(
            {
                "id": x,
                "question": r["question"] if ok else "",
                "answer": r["answer"] if ok else "",
                "status": r["status"],
                "attempts": r.get("attempts", 1),
            }
        )
    meta = {
        "name": name,
        "split": "heldout",
        "num_items": len(variants),
        "instruction": instruction,
        "sha256": sha,
        "family": {"answer": family.answer.value, "grading": family.grading.value},
        "attempts": ATTEMPTS,
        "rewriter": OPUS,
        "statuses": dict(Counter(v["status"] for v in variants)),
        "coverage": sum(v["status"] == "ok" for v in variants) / len(variants),
        "gepa_calls": calls_used("gepa"),
    }
    if not smoke:
        with fsspec.open(f"{HELDOUT_OUT}/variants/{name}.jsonl.gz", "wb") as f, gzip.open(f, "wt") as g:
            g.writelines(json.dumps(v) + "\n" for v in variants)
        with fsspec.open(f"{HELDOUT_OUT}/variants/{name}.meta.json", "w") as f:
            json.dump(meta, f, indent=2)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", action="append", required=True, help="name=family:prompt file")
    parser.add_argument("--heldout", default=None, help="variants-file name: rewrite the GSM8K held-out split")
    parser.add_argument("--smoke", type=int, default=0, help="first N items only (read before the full run)")
    parser.add_argument("--threads", type=int, default=2 * CONCURRENT_CALLS, help="items in flight")
    args = parser.parse_args()
    for spec in args.spec:
        name, rest = spec.split("=", 1)
        family_name, prompt = rest.split(":", 1)
        instruction, family = load_instruction(prompt), FAMILIES[family_name]
        if args.heldout:
            print(json.dumps(run_heldout(args.heldout, instruction, family, args.smoke, args.threads)))
            continue
        ids = mc_ids()
        print(json.dumps(run_dev2(name, instruction, family, ids[: args.smoke] if args.smoke else ids, args.threads)))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(threadName)s %(message)s")
    main()
