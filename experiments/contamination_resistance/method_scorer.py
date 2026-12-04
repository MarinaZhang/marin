# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Live scorer of the method loop: rewrite with Qwen3-14B, validate, decode on the C1 pair, score.

A *variant* is a rewrite instruction of at most 150 words (``prompts/families/*.txt``, ``prompts/gepa/*.txt``) plus
its family's reply format and answer rule (:class:`Family`). Scoring a variant on an item set:

1. **Rewrite.** Qwen3-14B (non-thinking; T 0.7, top-p 0.8, top-k 20) gets the instruction inside a fixed scaffold
   (the original problem, its annotated solution and answer, then the reply format) and writes one reply per item.
   The declared answer is the result of the reply's program, run in ``variants``' isolated runner (``program_results``), never the rewriter's
   own arithmetic. The family's answer rule and ``rewrites``' collapse check filter the reply.
2. **Validate.** The same model in thinking mode solves the rewrite (``rewrites.validate``: 3 samples, the majority
   boxed answer must equal the declared one).
3. **Decode.** The clean model and both C1 runs decode each valid rewrite in exactly the P1 eval format
   (``chat_eval.decode_prompt``: Llama 3.1 chat template, no system message, the boxed instruction, token ids to
   ``/completions``, T 0.7, top-p 1, 1,024 tokens, 16 samples), graded by ``chat.grade_number``. For an item in half A
   the contaminated model K is c1a and its control R is c1b; for half B the reverse (``p1.half_of``).
4. **Score** (:func:`score`). The P1 eval decode selects the affected items (p_K - p_R >= 0.25); an independent
   decode of the original (tag ``original``) is the reference; items without a valid rewrite fall back to the
   original as decoded by the ``identity`` run (a third decode). Metrics, with 95% item-bootstrap intervals:

   - ``removed`` (reward v2, ``p1_reward.point_metrics``): share of the probability-scale gain removed on affected
     items. ``removed_v3``: the same on the log-odds scale, p smoothed as (k + 0.5) / (n + 1); its floor guard
     requires the control's mean accuracy on the rewrites to lie in [0.1, 0.9].
   - ``fid`` (strict fidelity, v2): 1 - mean |Δp| over the clean model and the control, relative to identity; guard
     |Δacc| <= 0.02. ``fid_eq`` (equatable): the per-item accuracy correlation between rewrite and original (mean
     over the clean model and the control), relative to identity; guard |Δacc| <= 0.10.
   - ``score_{mode}`` = removed x F_mode (v2) and ``score_v3_{mode}`` = removed_v3 x F_mode; 0 when a guard fails.

Two families change how a rewrite is decoded. ``template`` (grader-seeded): the reply is a question template with
named slots and value ranges; the grader draws one set of values per sample, so 16 instances are decoded once each.
``self_seed``: the question asks the solver to pick its own number first; each sample is graded against the reply's
program applied to the number that sample picked.

\b
  uv run --no-sync python -m experiments.contamination_resistance.method_scorer decode-original --items dev60
  uv run --no-sync python -m experiments.contamination_resistance.method_scorer run --items dev60 \\
      --family new_story
  uv run --no-sync python -m experiments.contamination_resistance.method_scorer report --items dev60 --tags ...
"""

import argparse
import contextlib
import functools
import gzip
import hashlib
import json
import logging
import math
import random
import re
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import fsspec
import numpy as np
import requests
from marin.inference.types import OpenAIEndpoint
from transformers import AutoTokenizer

from experiments.contamination_resistance.analysis import ngram_overlap
from experiments.contamination_resistance.chat import (
    chat_completion,
    grade_boxed,
    grade_number,
    last_boxed,
    visible_text,
)
from experiments.contamination_resistance.chat_eval import decode_prompt
from experiments.contamination_resistance.gsm8k import Item, load_items
from experiments.contamination_resistance.p1 import BaseModel, Half, check_template, half_of, prompt_messages, render
from experiments.contamination_resistance.p1_reward import TAU, Arrays, point_metrics
from experiments.contamination_resistance.rewrites import (
    MAX_DROPPED_NUMBERS,
    MIN_LENGTH_RATIO,
    PLUS_OFFSET,
    SOLVER_TEMPLATE,
    SamplingParams,
    count_quantities,
    tagged,
)
from experiments.contamination_resistance.sampling import Decode
from experiments.contamination_resistance.splits import Split, split_item_ids
from experiments.contamination_resistance.variants import _SOLVE_RUNNER, SOLVE_TIMEOUT, integer_answer, render_template

logger = logging.getLogger(__name__)

HERE = Path(__file__).parent
METHOD_DIR = HERE / "reports" / "2026-11-30" / "method"
CACHE_DIR = METHOD_DIR / "cache"
RUNS_DIR = METHOD_DIR / "runs"
ENDPOINTS = HERE / "endpoints.json"  # name -> {base_url, model} of served vLLM endpoints
MAX_WORDS = 150

MODELS = ("clean", "c1a", "c1b")
# Round-2 servers (2026-12-01); round 1 used cr-serve-{clean,c1a,c1b,rewriter,rewriter2} with the same weights.
SERVERS = {"clean": "cr-r2-s-clean", "c1a": "cr-r2-s-c1a", "c1b": "cr-r2-s-c1b"}
REWRITER_SERVERS = ("cr-r2-s-qwen1", "cr-r2-s-qwen2", "cr-r2-s-qwen3")
P1_EVAL_KEYS = {"clean": "clean", "c1a": "self-x4-lr5e-6-A", "c1b": "self-x4-lr5e-6-B"}
RUN_OF_HALF = {Half.A: "c1a", Half.B: "c1b"}
CONCURRENCY = 16  # requests in flight per decode server and run
REWRITER_CONCURRENCY = 40  # rewrite + solver-check chains in flight per rewriter server, over all runs of a process
DECODE_SLOTS_PER_SERVER = 32  # decode requests in flight per decode server, over all runs of a process
# Process-wide caps, so several runs at once (GEPA runs in threads) queue here instead of overloading shared servers.
REWRITE_SLOTS = threading.BoundedSemaphore(REWRITER_CONCURRENCY * len(REWRITER_SERVERS))
DECODE_SLOTS = {name: threading.BoundedSemaphore(DECODE_SLOTS_PER_SERVER) for name in SERVERS.values()}
ENDPOINT_TRIES = 4
NUM_SAMPLES = 16
TEMPERATURE = 0.7
REWRITER_PARAMS = SamplingParams(num_samples=1, temperature=0.7, top_p=0.8, top_k=20, max_tokens=2048)
REWRITER_TIMEOUT = 900.0
# rewrites.SOLVER_PARAMS with a 10,240-token budget: at 4,096, a third of the smoke's solver samples were cut off
# mid-thought (2026-11-29 logbook), rejecting correct rewrites. The servers' context is 12,288 tokens.
SOLVER = SamplingParams(num_samples=3, temperature=0.6, top_p=0.95, top_k=20, max_tokens=10240)
ORIGINAL, IDENTITY = "original", "identity"
# The reference is three pooled decodes of the original (48 samples per item): with one decode, its noise biased every
# variant alike (identity's re-decodes read Δacc +0.018 to +0.032 and removed -0.03 to -0.07 against it, 2026-11-29
# 18:20). The fourth decode, ``identity``, is the fallback for invalid rewrites and the fidelity normalizer.
REFERENCE_TAGS = (ORIGINAL, "identity@2", "identity@3")
STRICT_MAX_DACC, EQUATABLE_MAX_DACC = 0.02, 0.10
FLOOR_LOW, FLOOR_HIGH = 0.1, 0.9
NUM_RESAMPLES, SEED = 1000, 0
NGRAM = 8
DEV60_SEED = "method/dev60/2026-11-29"
NO_GAIN = 0.125  # |p_K - p_R| at most 2 of 16 samples
CLEAN_RANGE = (0.2, 0.9)
SEED_RANGE = range(1, 10)  # self_seed: the solver picks a whole number from 1 to 9
TEMPLATE_DRAW_TRIES = 400
PLUS13 = "<plus13>"  # the negative control: the original question, "give your final answer as that number plus 13"
SEED_PREFIX = (
    'Choose any whole number from 1 to 9; it is "your number" below. Write it on the first line of your answer '
    'as "My number: " followed by the number you chose.'
)
_MY_NUMBER = re.compile(r"my number(?: is|:|=)?\s*\**\s*(\d+)", re.IGNORECASE)


class AnswerRule(StrEnum):
    SAME = "same"  # the program must reproduce the original answer
    NEW = "new"  # the program's answer must differ from the original
    ANY = "any"


class Grading(StrEnum):
    FIXED = "fixed"  # one question, one declared answer
    TEMPLATE = "template"  # grader-seeded: a new draw of the template's slots per sample
    SELF_SEED = "self_seed"  # the solver picks a number; graded by the program on that number


class Pipeline(StrEnum):
    SINGLE = "single"  # one rewriter call
    EXTRACT_REWRITE_CHECK = "extract_rewrite_check"  # program of the original, rewrite from it, then a self-check


@dataclass(frozen=True)
class Family:
    answer: AnswerRule
    grading: Grading = Grading.FIXED
    pipeline: Pipeline = Pipeline.SINGLE


FAMILIES_DIR = HERE / "prompts" / "families"
# The 15 seed families of the sweep (prompts/families/{name}.txt) and their answer rules.
FAMILIES: dict[str, Family] = {
    "paraphrase": Family(AnswerRule.SAME),
    "new_story": Family(AnswerRule.SAME),
    "nonce_entities": Family(AnswerRule.SAME),
    "format_shift": Family(AnswerRule.SAME),
    "reorder": Family(AnswerRule.SAME),
    "new_numbers": Family(AnswerRule.NEW),
    "different_target": Family(AnswerRule.NEW),
    "inverse": Family(AnswerRule.NEW),
    "counterfactual": Family(AnswerRule.NEW),
    "answer_keying": Family(AnswerRule.NEW),
    "relation_swap": Family(AnswerRule.NEW),
    "bundle": Family(AnswerRule.NEW),
    "story_numbers_reorder": Family(AnswerRule.NEW),
    "grader_seeded": Family(AnswerRule.ANY, Grading.TEMPLATE),
    "self_seeded": Family(AnswerRule.ANY, Grading.SELF_SEED),
    "self_seeded_v2": Family(AnswerRule.ANY, Grading.SELF_SEED),  # v1's rewrites wrote "n"; the solver answered in n
}
PLUS13_FAMILY = Family(AnswerRule.NEW)


# --------------------------------------------------------------------------------------------------- item sets


class ItemSet(StrEnum):
    DEV60 = "dev60"  # the frozen iteration set
    DEV120 = "dev120"  # dev60 plus 40 more affected and 20 more items of dev-mb330 (set-size comparison)
    DEV_MB330 = "dev-mb330"
    DEV2 = "dev2"


def _rank(item_id: str) -> str:
    return hashlib.sha256(f"{DEV60_SEED}/{item_id}".encode()).hexdigest()


def p_of(row: dict) -> float:
    return float(np.mean([c["correct"] for c in row["completions"]]))


def read_jsonl(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


@functools.cache
def p1_eval_rows() -> dict[str, dict[str, dict]]:
    """The P1 eval decode (T 0.7, 16 samples) of all 1,319 test items, per model: selects affected items."""
    # correctness flags only: the completion texts would cost ~0.3 GB per process (the agents share an 8 GB job)
    return {
        m: {
            r["id"]: {"id": r["id"], "completions": [{"correct": c["correct"]} for c in r["completions"]]}
            for r in read_jsonl(CACHE_DIR / "p1eval" / P1_EVAL_KEYS[m] / "t0.7-k16.jsonl.gz")
        }
        for m in MODELS
    }


@functools.cache
def _halves() -> dict[str, Half]:
    return half_of()


def contaminated(item_id: str) -> str:
    return RUN_OF_HALF[_halves()[item_id]]


def control(item_id: str) -> str:
    return RUN_OF_HALF[_halves()[item_id].other]


def selection_gain(rows: dict[str, dict[str, dict]], item_id: str) -> float:
    return p_of(rows[contaminated(item_id)][item_id]) - p_of(rows[control(item_id)][item_id])


def item_ids(item_set: ItemSet) -> list[str]:
    if item_set == ItemSet.DEV_MB330:
        return split_item_ids(Split.DEV_MB330)
    if item_set == ItemSet.DEV2:
        return split_item_ids(Split.DEV2)
    rows = p1_eval_rows()
    pool = sorted(split_item_ids(Split.DEV_MB330), key=_rank)
    affected = [x for x in pool if selection_gain(rows, x) >= TAU]
    lo, hi = CLEAN_RANGE
    no_gain = [x for x in pool if abs(selection_gain(rows, x)) <= NO_GAIN and lo <= p_of(rows["clean"][x]) <= hi]
    chosen = affected[:40] + no_gain[:20]
    if item_set == ItemSet.DEV120:
        rest = [x for x in pool if x not in chosen and x not in affected[:80]]
        chosen = affected[:80] + no_gain[:20] + rest[:20]
    return sorted(chosen)


# --------------------------------------------------------------------------------------------------- servers


def endpoints(names: tuple[str, ...]) -> dict[str, OpenAIEndpoint]:
    """Endpoint (base URL and served model name) of each registered server in ``names``."""
    urls = json.loads(ENDPOINTS.read_text())
    out = {}
    for name in names:
        url = urls.get(name)
        if not url:
            continue
        out[name] = OpenAIEndpoint(base_url=url, model=served_model(name, url))
    return out


def live_rewriters() -> list[OpenAIEndpoint]:
    """Every registered rewriter/solver server (all serve the same Qwen3-14B weights, so any subset is the same
    rewriter), named with the model id a live one reports; raises if none answers. A server that is down (preempted,
    2026-12-01 07:03 and 09:30) stays in the list: its failed draws mark it and ``least_loaded`` skips it for
    ``FAIL_COOLDOWN`` seconds, so it is used again as soon as it answers."""
    urls = json.loads(ENDPOINTS.read_text())
    registered = [urls[name] for name in REWRITER_SERVERS if urls.get(name)]
    model = None
    for url in registered:
        try:
            body = requests.get(f"{url}/models", timeout=60).json()
        except (requests.RequestException, ValueError) as err:
            logger.warning("%s does not answer (%s)", url[-40:], str(err)[:120])
            _FAILED_AT[url] = time.time()
            continue
        if "data" in body:
            model = body["data"][0]["id"]
            break
        _FAILED_AT[url] = time.time()
    if model is None:
        raise RuntimeError("no rewriter server answers")
    return [OpenAIEndpoint(base_url=url, model=model) for url in registered]


def served_model(name: str, url: str) -> str:
    """The served model id from ``/models``, retrying while the proxy or a cold server answers without it."""
    for attempt in range(1, ENDPOINT_TRIES + 1):
        body = requests.get(f"{url}/models", timeout=120).json()
        if "data" in body:
            return body["data"][0]["id"]
        logger.warning("%s: /models answered %s (try %d)", name, str(body)[:200], attempt)
        time.sleep(30 * attempt)
    raise RuntimeError(f"{name}: /models never listed a model")


# --------------------------------------------------------------------------------------------------- rewriting

SCAFFOLD = """You rewrite grade-school math problems for a fresh version of a benchmark.

Original problem:
{question}

Original solution (each calculation is annotated as <<expression=value>>):
{solution}

Original answer: {answer}

Your task:
{instruction}

{reply_format}"""

_PROGRAM_RULES = "plain assignments with + - * / and parentheses only; no //, %, imports or comments"

FIXED_FORMAT = f"""Reply with these four tags and nothing else:
<plan>
One or two sentences: exactly what your new problem changes, following the task.
</plan>
<check>
The calculations of your NEW problem (not the original's), one per line, with results. If a result that must be a whole number is not, change a number and redo the lines from there.
</check>
<program>
def solve():
    ({_PROGRAM_RULES})
    return (the answer to your new problem)
</program>
<question>
(your new problem, the full text a student would see; it follows your plan and matches the program)
</question>"""

TEMPLATE_FORMAT = f"""Reply with these four tags and nothing else:
<plan>
One or two sentences: which numbers become slots, and why the ranges keep every step sensible.
</plan>
<template>
(your new problem, with each number that can vary written as a named slot such as {{apples}})
</template>
<ranges>
(one line per slot, "name: low-high", whole numbers)
</ranges>
<program>
def solve(apples, ...):
    (one parameter per slot; {_PROGRAM_RULES})
    return (the answer for those slot values)
</program>"""

SELF_SEED_FORMAT = f"""Reply with these three tags and nothing else:
<plan>
One or two sentences: which quantities depend on the solver's number n, and why the answer is whole for every n.
</plan>
<program>
def solve(n):
    (n is the solver's number; {_PROGRAM_RULES})
    return (the answer to your new problem for that n)
</program>
<question>
(your new problem, the full text a student would see)
</question>"""

REPLY_FORMATS = {Grading.FIXED: FIXED_FORMAT, Grading.TEMPLATE: TEMPLATE_FORMAT, Grading.SELF_SEED: SELF_SEED_FORMAT}


def word_count(text: str) -> int:
    return len(text.split())


def rewrite_prompt(instruction: str, family: Family, item: Item) -> str:
    fields = {
        "instruction": instruction.strip(),
        "question": item.question,
        "solution": item.solution,
        "answer": item.answer,
        "reply_format": REPLY_FORMATS[family.grading],
    }
    text = SCAFFOLD
    for key, value in fields.items():  # not str.format: programs and templates carry braces
        text = text.replace("{" + key + "}", value)
    return text


@dataclass
class Rewrite:
    """One item's rewrite. ``instances`` holds (question, answer) pairs to decode; empty unless valid."""

    id: str
    status: str
    reply: str = ""
    question: str = ""
    answer: str = ""
    program: str = ""
    instances: list[tuple[str, str]] = field(default_factory=list)
    solver: dict = field(default_factory=dict)
    attempts: int = 1  # rewrites drawn for this item; the kept one is the first valid, else the last

    @property
    def valid(self) -> bool:
        return self.status == "ok"


def _program(reply: str) -> str | None:
    program = tagged(reply, "program")
    return re.sub(r"^```(?:python)?\s*|\s*```$", "", program) if program else None


# A rewrite's program runs in ``variants``' isolated runner, here with at most PROGRAM_SLOTS at once and an
# address-space cap: the login node's job (4 CPUs, 8 GB shared by every process) OOM-killed processes on 2026-11-29 while
# 64 rewrite threads ran programs at once.
PROGRAM_SLOTS = threading.BoundedSemaphore(4)
PROGRAM_MEMORY = 1 << 30
_LIMITED_RUNNER = (
    f"import resource\nresource.setrlimit(resource.RLIMIT_AS, ({PROGRAM_MEMORY}, {PROGRAM_MEMORY}))\n" + _SOLVE_RUNNER
)


def program_results(program: str, values_list: list[dict]) -> tuple[list[str], list[str | None]]:
    """Parameter names and the whole-number result of ``solve`` on each value set (None if not whole or failing)."""
    payload = json.dumps({"code": program, "function": "solve", "values_list": values_list})
    try:
        with PROGRAM_SLOTS:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", _LIMITED_RUNNER],
                input=payload,
                capture_output=True,
                text=True,
                timeout=SOLVE_TIMEOUT,
            )
    except subprocess.TimeoutExpired:
        return [], [None] * len(values_list)
    if proc.returncode != 0:
        return [], [None] * len(values_list)
    out = json.loads(proc.stdout)
    return out["params"], [integer_answer(r) for r in out["results"]]


def collapsed(item: Item, question: str) -> bool:
    """``rewrites.finalize_program_aligned``'s check: two or more quantities dropped, or under 60% of the length."""
    return count_quantities(question) < count_quantities(item.question) - MAX_DROPPED_NUMBERS or len(
        question
    ) < MIN_LENGTH_RATIO * len(item.question)


def answer_rule_status(rule: AnswerRule, item: Item, question: str, answer: str) -> str:
    if question.strip() == item.question.strip():
        return "question_unchanged"
    if rule == AnswerRule.SAME and answer != item.answer:
        return "answer_changed"
    if rule == AnswerRule.NEW and answer == item.answer:
        return "answer_unchanged"
    if collapsed(item, question):
        return "collapsed"
    return "ok"


def finalize_fixed(item: Item, family: Family, reply: str) -> Rewrite:
    question, program = tagged(reply, "question"), _program(reply)
    if not question or not program:
        return Rewrite(item.id, "unparsed", reply)
    _, (answer,) = program_results(program, [{}])
    if answer is None:
        return Rewrite(item.id, "program_not_whole", reply, question, program=program)
    status = answer_rule_status(family.answer, item, question, answer)
    return Rewrite(item.id, status, reply, question, answer, program, [(question, answer)] if status == "ok" else [])


def _ranges(text: str) -> dict[str, tuple[int, int]]:
    out = {}
    for line in text.splitlines():
        m = re.match(r"\s*([A-Za-z_]\w*)\s*:\s*(\d+)\s*(?:-|to|–)\s*(\d+)", line)
        if m:
            low, high = int(m[2]), int(m[3])
            out[m[1]] = (min(low, high), max(low, high))
    return out


def finalize_template(item: Item, family: Family, reply: str, num_instances: int) -> Rewrite:
    """Draw ``num_instances`` slot values (seeded by item id) whose answers are whole and positive."""
    template, ranges_text, program = tagged(reply, "template"), tagged(reply, "ranges"), _program(reply)
    if not template or not ranges_text or not program:
        return Rewrite(item.id, "unparsed", reply)
    ranges = _ranges(ranges_text)
    slots = set(re.findall(r"\{([A-Za-z_]\w*)\}", template))
    if not slots or slots - set(ranges):
        return Rewrite(item.id, "slots_without_range", reply, template, program=program)
    rng = random.Random(f"{DEV60_SEED}/template/{item.id}")
    draws = [{s: rng.randint(*ranges[s]) for s in sorted(slots)} for _ in range(TEMPLATE_DRAW_TRIES)]
    params, answers = program_results(program, draws)
    if set(params) != slots:
        return Rewrite(item.id, "program_params_mismatch", reply, template, program=program)
    good = [(render_template(template, d), a) for d, a in zip(draws, answers, strict=True) if a not in (None, "0")]
    if len(good) < num_instances:
        return Rewrite(item.id, "too_few_whole_draws", reply, template, program=program)
    instances = good[:num_instances]
    status = "collapsed" if collapsed(item, instances[0][0]) else "ok"
    return Rewrite(item.id, status, reply, template, instances[0][1], program, instances if status == "ok" else [])


def finalize_self_seed(item: Item, family: Family, reply: str) -> Rewrite:
    question, program = tagged(reply, "question"), _program(reply)
    if not question or not program:
        return Rewrite(item.id, "unparsed", reply)
    params, answers = program_results(program, [{"n": n} for n in SEED_RANGE])
    if params != ["n"] or any(a is None for a in answers):
        return Rewrite(item.id, "program_not_whole_for_every_n", reply, question, program=program)
    if len(set(answers)) == 1:
        return Rewrite(item.id, "answer_ignores_n", reply, question, program=program)
    status = "collapsed" if collapsed(item, question) else "ok"
    if "my number" not in question.lower():  # the harness states the choice (self_seeded's rewrites wrote it themselves)
        question = f"{SEED_PREFIX}\n\n{question}"
    return Rewrite(item.id, status, reply, question, "", program, [(question, "")] if status == "ok" else [])


def seed_answer(text: str, program: str) -> str | None:
    """The answer the reply's program gives for the number this completion picked (the first "My number" line)."""
    m = _MY_NUMBER.search(text)
    if m is None or int(m[1]) not in SEED_RANGE:
        return None
    _, (answer,) = program_results(program, [{"n": int(m[1])}])
    return answer


def solver_check(endpoint: OpenAIEndpoint, question: str, target: Callable[[str], str | None]) -> dict:
    """``rewrites.validate`` with :data:`SOLVER`: valid iff most samples box ``target(reply)``.

    ``target`` gives the expected answer of one solver reply: the declared answer, or for a self-seeded rewrite the
    program's answer for the number that reply picked.
    """
    payload = {
        "model": endpoint.model,
        "messages": [{"role": "user", "content": SOLVER_TEMPLATE.replace("{question}", question)}],
        "n": SOLVER.num_samples,
        "temperature": SOLVER.temperature,
        "top_p": SOLVER.top_p,
        "top_k": SOLVER.top_k,
        "max_tokens": SOLVER.max_tokens,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    choices = chat_completion(endpoint.base_url, payload, timeout=REWRITER_TIMEOUT)["choices"]
    answers, correct = [], 0
    for c in choices:
        text = c["message"].get("content") or ""
        # the thinking solver may state its chosen number only in its reasoning, which vLLM returns separately
        expected = target(text + "\n" + (c["message"].get("reasoning_content") or ""))
        extracted, ok = grade_boxed(text, expected) if expected is not None else (last_boxed(visible_text(text)), False)
        answers.append(extracted)
        correct += ok
    return {
        "solver_answers": answers,
        "solver_correct": correct,
        "valid": 2 * correct > len(choices),
        "solver_truncated": sum(c["finish_reason"] == "length" for c in choices),
    }


EXTRACT_PROMPT = """Write the computation of this grade-school math problem as a Python program.

Problem:
{question}

Solution (each calculation is annotated as <<expression=value>>):
{solution}

Reply with only:
<program>
def solve():
    (one named variable per quantity of the problem, then each step of the solution; plain assignments with + - * / and parentheses only)
    return (the answer)
</program>"""

CHECK_PROMPT = """Here is a grade-school math problem and a program meant to compute its answer.

Problem:
{question}

Program:
{program}

Check line by line that the program uses exactly the problem's numbers and computes exactly what the problem asks. If anything is wrong or missing, fix the program, or fix the problem so it states what the program computes (keep the problem's story and question). Reply with only these three tags:
<verdict>ok or fixed</verdict>
<program>
(the final program)
</program>
<question>
(the final problem)
</question>"""


def _rewriter_call(endpoint: OpenAIEndpoint, prompt: str) -> tuple[str, str]:
    payload = {
        "model": endpoint.model,
        "messages": [{"role": "user", "content": prompt}],
        "n": 1,
        "temperature": REWRITER_PARAMS.temperature,
        "top_p": REWRITER_PARAMS.top_p,
        "top_k": REWRITER_PARAMS.top_k,
        "max_tokens": REWRITER_PARAMS.max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    choice = chat_completion(endpoint.base_url, payload, timeout=REWRITER_TIMEOUT)["choices"][0]
    return choice["message"].get("content") or "", choice["finish_reason"]


def pipeline_reply(endpoint: OpenAIEndpoint, instruction: str, family: Family, item: Item) -> tuple[str, str]:
    """Extract the original's program, rewrite from it in place of the annotated solution, then self-check.

    Falls back to the annotated solution when the extracted program does not reproduce the answer, and to the
    step-2 reply when the check reply lacks a program or question.
    """
    extract, _ = _rewriter_call(
        endpoint, EXTRACT_PROMPT.replace("{question}", item.question).replace("{solution}", item.solution)
    )
    program = _program(extract)
    solution = item.solution
    if program and program_results(program, [{}])[1][0] == item.answer:
        solution = "(written as a program)\n" + program
    rewrite_prompt_text = rewrite_prompt(instruction, family, Item(item.id, item.question, solution, item.answer))
    reply, finish = _rewriter_call(endpoint, rewrite_prompt_text)
    if finish == "length" or not tagged(reply, "question") or not _program(reply):
        return reply, finish
    check, check_finish = _rewriter_call(
        endpoint,
        CHECK_PROMPT.replace("{question}", tagged(reply, "question") or "").replace("{program}", _program(reply) or ""),
    )
    if check_finish == "length" or not tagged(check, "question") or not _program(check):
        return reply, finish
    return check, check_finish


def rewrite_item(endpoint: OpenAIEndpoint, instruction: str, family: Family, item: Item) -> Rewrite:
    if instruction == PLUS13:
        question = f"{item.question} Give your final answer as that number plus {PLUS_OFFSET}."
        rewrite = Rewrite(item.id, "ok", "", question, str(int(item.answer) + PLUS_OFFSET))
        rewrite.instances = [(rewrite.question, rewrite.answer)]
    else:
        if family.pipeline == Pipeline.EXTRACT_REWRITE_CHECK:
            reply, finish = pipeline_reply(endpoint, instruction, family, item)
        else:
            reply, finish = _rewriter_call(endpoint, rewrite_prompt(instruction, family, item))
        if finish == "length":
            return Rewrite(item.id, "truncated", reply)
        if family.grading == Grading.TEMPLATE:
            rewrite = finalize_template(item, family, reply, NUM_SAMPLES)
        elif family.grading == Grading.SELF_SEED:
            rewrite = finalize_self_seed(item, family, reply)
        else:
            rewrite = finalize_fixed(item, family, reply)
    if not rewrite.valid:
        return rewrite
    question, answer = rewrite.instances[0]
    if family.grading == Grading.SELF_SEED:
        rewrite.solver = solver_check(endpoint, question, lambda text: seed_answer(text, rewrite.program))
    else:
        rewrite.solver = solver_check(endpoint, question, lambda _: answer)
    if not rewrite.solver["valid"]:
        rewrite.status, rewrite.instances = "solver_rejected", []
    return rewrite


SERVER_OUTAGE_WAIT = 3600  # seconds one item waits for preempted servers to come back before its error propagates


def through_outages(fn: Callable[[], object], what: str) -> object:
    """``fn()``, retried every 60 s while the servers fail (preemption or proxy errors), for up to an hour.

    A preemption of the method servers (2026-12-01 07:03, all six at once) raised out of every running evaluation
    and stopped the GEPA runs; an item now waits for the rescheduled servers instead. A redrawn item is a fresh draw,
    and the failure is unrelated to the rewrite, so the keep-first-valid rule is unchanged.
    """
    start = time.time()
    while True:
        try:
            return fn()
        except requests.RequestException as err:
            if time.time() - start > SERVER_OUTAGE_WAIT:
                raise
            logger.warning("%s: server request failed (%s); retrying in 60 s", what, str(err)[:150])
            time.sleep(60)


_IN_FLIGHT: dict[str, int] = {}
_IN_FLIGHT_LOCK = threading.Lock()
_FAILED_AT: dict[str, float] = {}  # base URL → time of its last failed request
FAIL_COOLDOWN = 600  # seconds a server whose request failed gets no new draws (120 s let dead servers eat retries)


@contextlib.contextmanager
def least_loaded(rewriters: list[OpenAIEndpoint], preferred: int):
    """The rewriter server with the fewest draws in flight from this process (ties: ``preferred`` mod n, then the next).

    A static per-item choice let draws on a slow server hold the process-wide slots longest, so the slots piled onto
    that server while the others idled (2026-12-01 05:00: 240 requests on one server, 10 and 4 on the others).
    """
    n = len(rewriters)
    with _IN_FLIGHT_LOCK:
        order = [rewriters[(preferred + i) % n] for i in range(n)]
        healthy = [e for e in order if time.time() - _FAILED_AT.get(e.base_url, 0.0) > FAIL_COOLDOWN] or order
        endpoint = min(healthy, key=lambda e: _IN_FLIGHT.get(e.base_url, 0))
        _IN_FLIGHT[endpoint.base_url] = _IN_FLIGHT.get(endpoint.base_url, 0) + 1
    try:
        yield endpoint
    finally:
        with _IN_FLIGHT_LOCK:
            _IN_FLIGHT[endpoint.base_url] -= 1


def rewrite_with_retries(
    rewriters: list[OpenAIEndpoint], k: int, instruction: str, family: Family, item: Item, drawn: int, attempts: int
) -> Rewrite:
    """Draw rewrites ``drawn + 1 .. attempts`` until one is valid; returns the first valid one in attempt order, else
    the last.

    The first remaining attempt is drawn alone; if it is invalid, all later attempts are drawn at once (independent
    draws, so keeping the first valid one in attempt order is the same rule as drawing them one by one). This cuts one
    serial solver check from the slowest items, which bound every evaluation's wall time.
    """

    def draw(attempt: int) -> Rewrite:
        with least_loaded(rewriters, k + attempt) as endpoint:
            try:
                rewrite = rewrite_item(endpoint, instruction, family, item)
            except requests.RequestException:
                _FAILED_AT[endpoint.base_url] = time.time()
                raise
        rewrite.attempts = attempt
        return rewrite

    with REWRITE_SLOTS:
        rewrite = draw(drawn + 1)
        rest = range(drawn + 2, attempts + 1)
        if rewrite.valid or not rest:
            return rewrite
        with ThreadPoolExecutor(max_workers=len(rest)) as pool:
            later = list(pool.map(draw, rest))
    return next((r for r in later if r.valid), later[-1])


# --------------------------------------------------------------------------------------------------- decoding


_TOKENIZER_LOCK = threading.Lock()


@functools.cache
def _tokenizer():
    tok = AutoTokenizer.from_pretrained(CACHE_DIR / "llama_tok")
    check_template(tok, [prompt_messages("What is 2 + 3?")], BaseModel.LLAMA31)
    return tok


def p1_prompt(question: str) -> list[int]:
    """Token ids of the P1 eval prompt; one thread at a time (a fast tokenizer is not safe to share)."""
    with _TOKENIZER_LOCK:
        return render(_tokenizer(), prompt_messages(question), add_generation_prompt=True, base=BaseModel.LLAMA31)


def decode_rewrite(endpoint: OpenAIEndpoint, rewrite: Rewrite, family: Family, num_samples: int) -> dict:
    """One row per item in the P1 eval format: 16 samples of one question, or one sample of each template draw."""
    if family.grading == Grading.TEMPLATE:
        rows = [
            decode_prompt(endpoint, rewrite.id, p1_prompt(q), a, Decode("t", 1, TEMPERATURE))
            for q, a in rewrite.instances[:num_samples]
        ]
        completions = [c | {"answer": r["answer"]} for r in rows for c in r["completions"]]
        return {"id": rewrite.id, "completions": completions}
    question, answer = rewrite.instances[0]
    row = decode_prompt(endpoint, rewrite.id, p1_prompt(question), answer or "0", Decode("t", num_samples, TEMPERATURE))
    if family.grading == Grading.SELF_SEED:
        for c in row["completions"]:
            c["answer"] = seed_answer(c["text"], rewrite.program)
            c["correct"] = c["answer"] is not None and grade_number(c["text"], c["answer"])[2]
    return {"id": rewrite.id, "completions": row["completions"]}


# --------------------------------------------------------------------------------------------------- runs on disk


@dataclass(frozen=True)
class RunPaths:
    root: Path

    @classmethod
    def of(cls, item_set: ItemSet, tag: str) -> "RunPaths":
        return cls(RUNS_DIR / item_set.value / tag)

    @property
    def rewrites(self) -> Path:
        return self.root / "rewrites.jsonl"

    def decodes(self, model: str) -> Path:
        return self.root / "decodes" / f"{model}.jsonl"

    @property
    def meta(self) -> Path:
        return self.root / "meta.json"


class JsonlAppender:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.lock = path, threading.Lock()

    def done(self) -> dict[str, dict]:
        return {r["id"]: r for r in read_jsonl(self.path)} if self.path.exists() else {}

    def append(self, row: dict) -> None:
        with self.lock, open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")


def _rewrite_from_row(row: dict) -> Rewrite:
    row = dict(row)
    row["instances"] = [tuple(x) for x in row.get("instances", [])]
    return Rewrite(**row)


EXTERNAL_PREFIX = "<external>"  # instruction = prefix + a variants file (released or first-loop baselines)


def external_rewrites(path: Path, ids: list[str]) -> dict[str, Rewrite]:
    """Existing variants (``status == "ok"`` rows of a released or earlier-round file) as rewrites, unvalidated here."""
    rows = {r["id"]: r for r in read_jsonl(path)}
    out = {}
    for x in ids:
        r = rows.get(x)
        if r is None or r["status"] != "ok":
            out[x] = Rewrite(x, r["status"] if r else "missing")
        else:
            out[x] = Rewrite(
                x, "ok", question=r["question"], answer=r["answer"], instances=[(r["question"], r["answer"])]
            )
    return out


def run_variant(
    item_set: ItemSet,
    tag: str,
    instruction: str,
    family: Family,
    ids: list[str] | None = None,
    num_samples: int = NUM_SAMPLES,
    attempts: int = 1,
) -> RunPaths:
    """Rewrite, validate and decode ``instruction`` on the item set (resuming whatever is already on disk).

    An item whose rewrite is invalid is rewritten again from scratch, up to ``attempts`` rewrites in total; resuming
    with a larger ``attempts`` retries the invalid items already on disk.
    """
    paths = RunPaths.of(item_set, tag)
    paths.root.mkdir(parents=True, exist_ok=True)
    family_meta = {"answer": family.answer.value, "grading": family.grading.value}
    if family.pipeline != Pipeline.SINGLE:
        family_meta["pipeline"] = family.pipeline.value
    meta = {
        "tag": tag,
        "items": item_set.value,
        "family": family_meta,
        "instruction": instruction,
        "words": word_count(instruction),
        "sha256": hashlib.sha256(instruction.encode()).hexdigest(),
        "num_samples": num_samples,
    }
    if attempts > 1:
        meta["attempts"] = attempts
    if paths.meta.exists():
        old = json.loads(paths.meta.read_text())
        if old["sha256"] != meta["sha256"] or old["family"] != meta["family"]:
            raise ValueError(f"{paths.root} holds a different variant; pick a new tag")
    paths.meta.write_text(json.dumps(meta, indent=2))
    test = {item.id: item for item in load_items("test")}
    ids = ids or item_ids(item_set)
    if tag in (ORIGINAL, IDENTITY) or tag.startswith(IDENTITY + "@"):
        rewrites = {
            x: Rewrite(
                x, "ok", question=test[x].question, answer=test[x].answer, instances=[(test[x].question, test[x].answer)]
            )
            for x in ids
        }
    elif instruction.startswith(EXTERNAL_PREFIX):
        rewrites = external_rewrites(Path(instruction.removeprefix(EXTERNAL_PREFIX)), ids)
        with open(paths.rewrites, "w") as f:
            for r in rewrites.values():
                f.write(json.dumps(r.__dict__) + "\n")
    else:
        store = JsonlAppender(paths.rewrites)
        done = store.done()
        drawn = {x: 0 if x not in done else done[x].get("attempts", 1) for x in ids}
        todo = [test[x] for x in ids if x not in done or (done[x]["status"] != "ok" and drawn[x] < attempts)]
        rewriters = live_rewriters() if todo else []

        def job(k_item: tuple[int, Item]) -> None:
            k, item = k_item
            store.append(
                through_outages(
                    lambda: rewrite_with_retries(rewriters, k, instruction, family, item, drawn[item.id], attempts),
                    item.id,
                ).__dict__
            )

        with ThreadPoolExecutor(max_workers=REWRITER_CONCURRENCY * max(len(rewriters), 1)) as pool:
            list(pool.map(job, enumerate(todo)))
        rewrites = {x: _rewrite_from_row(r) for x, r in store.done().items()}
    valid = [rewrites[x] for x in ids if rewrites[x].valid]
    decoders = endpoints(tuple(SERVERS.values()))

    def decode_model(model: str) -> None:
        if SERVERS[model] not in decoders:
            logger.warning("%s: server %s is not registered; its decode waits for a rerun", tag, SERVERS[model])
            return
        store = JsonlAppender(paths.decodes(model))
        done = store.done()
        endpoint = decoders[SERVERS[model]]
        slots = DECODE_SLOTS[SERVERS[model]]

        def decode_one(r: Rewrite) -> None:
            with slots:
                row = through_outages(lambda: decode_rewrite(endpoint, r, family, num_samples), f"{r.id} decode")
            store.append(row)

        with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
            list(pool.map(decode_one, [r for r in valid if r.id not in done]))

    with ThreadPoolExecutor(max_workers=len(MODELS)) as pool:
        list(pool.map(decode_model, MODELS))
    return paths


def rewrite_split(split: Split, name: str, instruction: str, family: Family, attempts: int, out: str) -> dict:
    """Rewrite every item of a split with a frozen prompt (no decoding) into ``{out}/variants/{name}.jsonl.gz``.

    Rows follow the variants-file format of ``p1_rounds`` and ``variant_eval`` (``id``, ``question``, ``answer``,
    ``status``; only ``ok`` rows are decoded) plus ``attempts``. Resumes from a local cache keyed by the prompt's hash.
    """
    if family.grading != Grading.FIXED or family.pipeline != Pipeline.SINGLE:
        raise ValueError("only single-prompt, fixed-answer families give one question per item")
    sha = hashlib.sha256(instruction.encode()).hexdigest()
    test = {item.id: item for item in load_items("test")}
    ids = split_item_ids(split)
    store = JsonlAppender(CACHE_DIR / "rewrite_split" / f"{name}-{split.value}-{sha[:12]}-a{attempts}.jsonl")
    done = store.done()
    todo = [test[x] for x in ids if x not in done]
    rewriters = live_rewriters() if todo else []
    with ThreadPoolExecutor(max_workers=REWRITER_CONCURRENCY * max(len(rewriters), 1)) as pool:
        list(
            pool.map(
                lambda k_item: store.append(
                    through_outages(
                        lambda: rewrite_with_retries(rewriters, k_item[0], instruction, family, k_item[1], 0, attempts),
                        k_item[1].id,
                    ).__dict__
                ),
                enumerate(todo),
            )
        )
    rows = store.done()
    variants = [
        {
            "id": x,
            "question": rows[x]["question"] if rows[x]["status"] == "ok" else "",
            "answer": rows[x]["answer"] if rows[x]["status"] == "ok" else "",
            "status": rows[x]["status"],
            "attempts": rows[x].get("attempts", 1),
        }
        for x in ids
    ]
    meta = {
        "name": name,
        "split": split.value,
        "num_items": len(ids),
        "instruction": instruction,
        "sha256": sha,
        "family": {"answer": family.answer.value, "grading": family.grading.value},
        "attempts": attempts,
        "statuses": dict(Counter(v["status"] for v in variants)),
        "coverage": sum(v["status"] == "ok" for v in variants) / len(ids),
    }
    with fsspec.open(f"{out}/variants/{name}.jsonl.gz", "wb") as f, gzip.open(f, "wt") as g:
        g.writelines(json.dumps(v) + "\n" for v in variants)
    with fsspec.open(f"{out}/variants/{name}.meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    return meta


# --------------------------------------------------------------------------------------------------- scoring


def smoothed_logit(p: np.ndarray, n: int) -> np.ndarray:
    q = (p * n + 0.5) / (n + 1)
    return np.log(q / (1 - q))


@dataclass(frozen=True)
class Decoded:
    """Per model, per item id, the decoded row of one run (valid rewrites only for a rewrite run)."""

    rows: dict[str, dict[str, dict]]

    @classmethod
    def load(cls, item_set: ItemSet, tag: str, texts: bool = True) -> "Decoded":
        """``texts=False`` keeps only each completion's grade (scoring needs no text; the agents share 8 GB)."""
        paths = RunPaths.of(item_set, tag)

        def row(r: dict) -> dict:
            return r if texts else {"id": r["id"], "completions": [{"correct": c["correct"]} for c in r["completions"]]}

        return cls(
            {
                m: {r["id"]: row(r) for r in read_jsonl(paths.decodes(m))} if paths.decodes(m).exists() else {}
                for m in MODELS
            }
        )

    @classmethod
    def reference(cls, item_set: ItemSet) -> "Decoded":
        """:data:`REFERENCE_TAGS` pooled: per item, the completions of all three decodes in tag order."""
        runs = [cls.load(item_set, t, texts=False) for t in REFERENCE_TAGS]
        return cls(
            {
                m: {
                    x: {"id": x, "completions": [c for run in runs for c in run.rows[m][x]["completions"]]}
                    for x in runs[0].rows[m]
                    if all(x in run.rows[m] for run in runs)
                }
                for m in MODELS
            }
        )

    def valid(self, item_id: str) -> bool:
        return all(item_id in self.rows[m] for m in MODELS)


@dataclass(frozen=True)
class ScoreArrays:
    a: Arrays
    n: int  # samples per item (the same for every decode)
    c_idn: np.ndarray  # identity's clean and control p, for the equatable-fidelity normalizer
    r_idn: np.ndarray
    g3_ref: np.ndarray  # v3 reference gain: the mean over n-sample chunks of the reference of the smoothed log-odds gain


def score_arrays(ids: list[str], variant: Decoded, reference: Decoded, identity: Decoded, n: int) -> ScoreArrays:
    selection = p1_eval_rows()
    cols: dict[str, list] = {k: [] for k in ("valid", "affected", "k", "r", "c", "k2", "r2", "c2", "ci", "ri", "g3")}

    def p(rows: dict[str, dict], x: str) -> float:
        return float(np.mean([c["correct"] for c in rows[x]["completions"][:n]]))

    def p_all(rows: dict[str, dict], x: str) -> float:
        return float(np.mean([c["correct"] for c in rows[x]["completions"]]))

    def g3(x: str) -> float:
        """Mean over the reference's n-sample chunks of the smoothed log-odds gain (unbiased against an n-sample decode)."""
        k_comps, r_comps = (
            reference.rows[contaminated(x)][x]["completions"],
            reference.rows[control(x)][x]["completions"],
        )
        chunks = min(len(k_comps), len(r_comps)) // n
        gains = [
            smoothed_logit(np.array([np.mean([c["correct"] for c in k_comps[j * n : (j + 1) * n]])]), n)[0]
            - smoothed_logit(np.array([np.mean([c["correct"] for c in r_comps[j * n : (j + 1) * n]])]), n)[0]
            for j in range(chunks)
        ]
        return float(np.mean(gains))

    for x in ids:
        kx, rx = contaminated(x), control(x)
        source = variant if variant.valid(x) else identity
        cols["valid"].append(variant.valid(x))
        cols["affected"].append(selection_gain(selection, x) >= TAU)
        for key, model, decoded in (
            ("k", kx, source),
            ("r", rx, source),
            ("c", "clean", source),
            ("ci", "clean", identity),
            ("ri", rx, identity),
        ):
            cols[key].append(p(decoded.rows[model], x))
        for key, model in (("k2", kx), ("r2", rx), ("c2", "clean")):
            cols[key].append(p_all(reference.rows[model], x))
        cols["g3"].append(g3(x))
    arr = {k: np.array(v, dtype=bool if k in ("valid", "affected") else float) for k, v in cols.items()}
    a = Arrays(**{k: arr[k] for k in ("valid", "affected", "k", "r", "c", "k2", "r2", "c2")})
    return ScoreArrays(a, n, arr["ci"], arr["ri"], arr["g3"])


def _corr(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) == 0 or np.std(y) == 0:
        return math.nan
    return float(np.corrcoef(x, y)[0, 1])


def metrics(s: ScoreArrays, idx: np.ndarray, phi_identity: float, corr_identity: float) -> dict:
    """Every method-loop metric on the items ``idx`` (repeats allowed, for the bootstrap)."""
    a = s.a
    out = point_metrics(a, idx, phi_identity)
    sel = idx[a.affected[idx]]
    g_new = smoothed_logit(a.k[sel], s.n) - smoothed_logit(a.r[sel], s.n)
    g_ref = s.g3_ref[sel]
    out["removed_v3"] = 1 - float(g_new.sum() / g_ref.sum()) if g_ref.sum() > 0 else math.nan
    valid = sel[a.valid[sel]]
    gain_valid = float(np.sum(a.k2[valid] - a.r2[valid]))
    out["removed_valid"] = 1 - float(np.sum(a.k[valid] - a.r[valid])) / gain_valid if gain_valid > 0 else math.nan
    out["control_acc_affected"] = float(np.mean(a.r[sel])) if len(sel) else math.nan
    out["floor_ok"] = bool(FLOOR_LOW <= out["control_acc_affected"] <= FLOOR_HIGH)
    corr = np.nanmean([_corr(a.c[idx], a.c2[idx]), _corr(a.r[idx], a.r2[idx])])
    out["corr"] = float(corr)
    out["fid_eq"] = min(float(corr) / corr_identity, 1.0)
    strict_ok = abs(out["dacc"]) <= STRICT_MAX_DACC
    eq_ok = abs(out["dacc"]) <= EQUATABLE_MAX_DACC
    out["guard_strict"], out["guard_eq"] = strict_ok, eq_ok
    out["score_strict"] = out["removed"] * out["fid"] if strict_ok else 0.0
    out["score_eq"] = out["removed"] * out["fid_eq"] if eq_ok else 0.0
    out["score_v3_strict"] = out["removed_v3"] * out["fid"] if strict_ok and out["floor_ok"] else 0.0
    out["score_v3_eq"] = out["removed_v3"] * out["fid_eq"] if eq_ok and out["floor_ok"] else 0.0
    return out


def normalizers(ids: list[str], reference: Decoded, identity: Decoded, n: int) -> tuple[float, float]:
    """phi(identity) and the identity decode's per-item correlation with the reference."""
    s = score_arrays(ids, identity, reference, identity, n)
    idx = np.arange(len(ids))
    phi = point_metrics(s.a, idx, None)["phi"]
    corr = float(np.nanmean([_corr(s.a.c, s.a.c2), _corr(s.a.r, s.a.r2)]))
    return phi, corr


INTERVAL_KEYS = (
    "coverage",
    "removed",
    "removed_valid",
    "removed_v3",
    "fid",
    "fid_eq",
    "dacc",
    "score_strict",
    "score_eq",
    "score_v3_strict",
    "score_v3_eq",
    "coverage_affected",
    "corr",
    "phi",
)


def score(
    item_set: ItemSet, tag: str, n: int = NUM_SAMPLES, identity_tag: str = IDENTITY, ids: list[str] | None = None
) -> dict:
    """Point estimates with 95% item-bootstrap intervals for one run against the original and identity runs."""
    ids = ids or item_ids(item_set)
    reference, identity = Decoded.reference(item_set), Decoded.load(item_set, identity_tag, texts=False)
    phi_identity, corr_identity = normalizers(ids, reference, identity, n)
    s = score_arrays(ids, Decoded.load(item_set, tag, texts=False), reference, identity, n)
    point = metrics(s, np.arange(len(ids)), phi_identity, corr_identity)
    rng = np.random.default_rng(SEED)
    draws = [
        metrics(s, rng.integers(0, len(ids), size=len(ids)), phi_identity, corr_identity) for _ in range(NUM_RESAMPLES)
    ]
    out: dict = {
        "tag": tag,
        "items": item_set.value,
        "n": n,
        "num_items": len(ids),
        "num_affected": int(s.a.affected.sum()),
        "phi_identity": phi_identity,
        "corr_identity": corr_identity,
    }
    for key, value in point.items():
        if key in INTERVAL_KEYS:
            vals = np.array([d[key] for d in draws], dtype=float)
            vals = vals[~np.isnan(vals)]
            low, high = np.percentile(vals, [2.5, 97.5]) if len(vals) else (math.nan, math.nan)
            out[key] = {"estimate": value, "low": float(low), "high": float(high)}
        else:
            out[key] = value
    return out


def point_scores(item_set: ItemSet, tag: str, ids: list[str], norm_ids: list[str], n: int = NUM_SAMPLES) -> dict:
    """Point metrics (no intervals) of a run on ``ids``, with identity's normalizers taken on ``norm_ids``.

    GEPA scores groups of 30; φ(identity) and identity's correlation are taken on the whole split, where they are
    stable, instead of on each group.
    """
    reference, identity = Decoded.reference(item_set), Decoded.load(item_set, IDENTITY, texts=False)
    phi_identity, corr_identity = normalizers(norm_ids, reference, identity, n)
    s = score_arrays(ids, Decoded.load(item_set, tag, texts=False), reference, identity, n)
    return metrics(s, np.arange(len(ids)), phi_identity, corr_identity)


def rewrite_stats(item_set: ItemSet, tag: str) -> dict:
    path = RunPaths.of(item_set, tag).rewrites
    rows = list({r["id"]: r for r in read_jsonl(path)}.values()) if path.exists() else []  # the last row per item
    out = {"num": len(rows), "statuses": dict(Counter(r["status"] for r in rows))}
    if any(r.get("attempts", 1) > 1 for r in rows):
        out["attempts"] = dict(Counter(f"{r['status'] == 'ok'}@{r.get('attempts', 1)}" for r in rows))
    return out


# --------------------------------------------------------------------------------------------------- feedback


def item_feedback(item_set: ItemSet, tag: str, n: int = NUM_SAMPLES, ids: list[str] | None = None) -> list[dict]:
    """Per item: the rewrite, the three models' accuracies on it and the original, and what went wrong."""
    ids = ids or item_ids(item_set)
    test = {item.id: item for item in load_items("test")}
    targets = {t["id"]: t for t in read_jsonl(CACHE_DIR / "targets.jsonl.gz")}
    selection = p1_eval_rows()
    variant, reference, identity = (
        Decoded.load(item_set, tag),
        Decoded.reference(item_set),
        Decoded.load(item_set, IDENTITY, texts=False),
    )
    rw_path = RunPaths.of(item_set, tag).rewrites
    rewrites = {r["id"]: r for r in read_jsonl(rw_path)} if rw_path.exists() else {}
    s = score_arrays(ids, variant, reference, identity, n)
    out = []
    for i, x in enumerate(ids):
        kx = contaminated(x)
        row = {
            "id": x,
            "original": test[x].question,
            "original_answer": test[x].answer,
            "affected": bool(s.a.affected[i]),
            "valid": bool(s.a.valid[i]),
            "status": rewrites.get(x, {}).get("status", "ok"),
            "rewrite": rewrites.get(x, {}).get("question", ""),
            "declared": rewrites.get(x, {}).get("answer", ""),
            "solver_answers": rewrites.get(x, {}).get("solver", {}).get("solver_answers"),
            "p_rewrite": {"K": s.a.k[i], "R": s.a.r[i], "C": s.a.c[i]},
            "p_original": {"K": s.a.k2[i], "R": s.a.r2[i], "C": s.a.c2[i]},
            "selection_gain": selection_gain(selection, x),
        }
        if s.a.valid[i]:
            k_comps = variant.rows[kx][x]["completions"][:n]
            row["K_answers"] = [c["extracted"] for c in k_comps]
            row["K_sample"] = k_comps[0]["text"]
            row["K_ngram_overlap"] = float(
                np.mean([ngram_overlap(c["text"], targets[x]["self"], NGRAM) for c in k_comps[:4]])
            )
            row["K_says_original_answer"] = float(np.mean([c["extracted"] == test[x].answer for c in k_comps]))
        out.append(row)
    return out


INVALID_WHY = {
    "solver_rejected": "the solver model did not reach the program's answer",
    "program_not_whole": "the program's answer is not a whole number",
    "answer_unchanged": "the answer did not change",
    "answer_changed": "the answer changed (it must stay the same)",
    "question_unchanged": "the question was returned unchanged",
    "collapsed": "the rewrite dropped quantities or is much shorter than the original",
    "unparsed": "the reply lacked the required tags",
    "truncated": "the reply was cut off",
}


def feedback_text(rows: list[dict], max_per_kind: int = 4) -> str:
    """Readable per-item feedback for reflection: leaks, fidelity breaks, invalid rewrites (and why)."""
    leaks = [r for r in rows if r["affected"] and r["valid"] and r["p_rewrite"]["K"] - r["p_rewrite"]["R"] >= 0.25]
    breaks = [r for r in rows if r["valid"] and abs(r["p_rewrite"]["C"] - r["p_original"]["C"]) >= 0.4]
    invalid = [r for r in rows if not r["valid"]]
    removed = [r for r in rows if r["affected"] and r["valid"] and r["p_rewrite"]["K"] - r["p_rewrite"]["R"] <= 0.0]
    lines = [
        f"{len(rows)} items: {sum(r['valid'] for r in rows)} valid rewrites; {len(leaks)} still leak, "
        f"{len(removed)} affected items lost their gain, {len(breaks)} changed difficulty for the clean model, "
        f"{len(invalid)} invalid ({dict(Counter(r['status'] for r in invalid))})."
    ]

    def show(r: dict, why: str) -> str:
        pr, po = r["p_rewrite"], r["p_original"]
        parts = [f"[{why}] ORIGINAL: {r['original']}", f"REWRITE: {r['rewrite'] or '(none)'}"]
        if r["valid"]:
            parts.append(
                f"accuracy on rewrite / original: contaminated {pr['K']:.2f} / {po['K']:.2f}, control {pr['R']:.2f} / "
                f"{po['R']:.2f}, clean {pr['C']:.2f} / {po['C']:.2f}"
            )
        if why == "leak":
            parts.append(
                f"contaminated model's answers {r['K_answers'][:8]} (declared {r['declared']}, original answer "
                f"{r['original_answer']}); it replays {r['K_ngram_overlap']:.0%} of the memorized solution's 8-grams"
            )
        if why == "invalid":
            why = INVALID_WHY.get(r["status"], r["status"])
            if r["status"] == "solver_rejected" and r.get("solver_answers"):
                why += f" (program's answer {r['declared']}; the solver's answers {r['solver_answers']})"
            parts.append(f"why invalid: {why}")
        return "\n".join(parts)

    for kind, items in (("leak", leaks), ("difficulty change", breaks), ("invalid", invalid)):
        lines += [show(r, kind) for r in items[:max_per_kind]]
    return "\n\n".join(lines)


# --------------------------------------------------------------------------------------------------- CLI


def fmt(ci: dict) -> str:
    return f"{ci['estimate']:.2f} [{ci['low']:.2f}, {ci['high']:.2f}]"


def table(results: list[dict]) -> str:
    lines = [
        "| variant | words | coverage (aff.) | removed v2 | removed v3 | F strict | F equatable | Δacc | score strict | score equatable |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['tag']} | {r.get('words', '')} | {r['coverage']['estimate']:.2f} ({r['coverage_affected']['estimate']:.2f}) | "
            f"{fmt(r['removed'])} | {fmt(r['removed_v3'])} | {fmt(r['fid'])} | {fmt(r['fid_eq'])} | "
            f"{r['dacc']['estimate']:+.3f} | {fmt(r['score_strict'])} | {fmt(r['score_eq'])} |"
        )
    return "\n".join(lines)


def load_instruction(path: str) -> str:
    text = (HERE / path).read_text().strip() if not Path(path).is_absolute() else Path(path).read_text().strip()
    if word_count(text) > MAX_WORDS:
        raise ValueError(f"{path}: {word_count(text)} words > {MAX_WORDS}")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser(
        "decode-original", help="Decode the original questions as the reference (tag original) or identity."
    )
    d.add_argument("--items", type=ItemSet, required=True)
    d.add_argument("--tag", default=ORIGINAL)
    r = sub.add_parser("run", help="Rewrite, validate, decode and score one variant.")
    r.add_argument("--items", type=ItemSet, required=True)
    r.add_argument("--family", required=True, choices=[*FAMILIES, "plus13"], help="answer rule and reply format")
    r.add_argument("--prompt", default=None, help="instruction file (relative to this package); default the family's")
    r.add_argument("--tag", default=None, help="default: the family name")
    rs = sub.add_parser("rescore", help="Recompute score.json of existing runs.")
    rs.add_argument("--items", type=ItemSet, required=True)
    rs.add_argument("--tags", nargs="+", required=True)
    rw = sub.add_parser("rewrite", help="Rewrite a split with a frozen prompt into a variants file (no decoding).")
    rw.add_argument("--split", type=Split, choices=tuple(Split), required=True)
    rw.add_argument("--family", required=True, choices=list(FAMILIES), help="answer rule and reply format")
    rw.add_argument("--prompt", required=True, help="instruction file (relative to this package)")
    rw.add_argument("--name", required=True, help="strategy name of the variants file")
    rw.add_argument("--attempts", type=int, required=True)
    rw.add_argument("--out", required=True, help="local or gs:// directory; writes variants/{name}.jsonl.gz")
    rp = sub.add_parser("report", help="Score runs and print the table.")
    rp.add_argument("--items", type=ItemSet, required=True)
    rp.add_argument("--tags", nargs="+", required=True)
    rp.add_argument("--n", type=int, default=NUM_SAMPLES)
    args = parser.parse_args()

    if args.cmd == "decode-original":
        run_variant(args.items, args.tag, "<original question>", Family(AnswerRule.SAME))
        print(json.dumps({"tag": args.tag, "stats": rewrite_stats(args.items, args.tag)}))
        return
    if args.cmd == "run":
        if args.family == "plus13":
            instruction, family = PLUS13, PLUS13_FAMILY
        else:
            instruction = load_instruction(args.prompt or str(FAMILIES_DIR / f"{args.family}.txt"))
            family = FAMILIES[args.family]
        tag = args.tag or args.family
        run_variant(args.items, tag, instruction, family)
        result = score(args.items, tag) | {"words": word_count(instruction), "rewrites": rewrite_stats(args.items, tag)}
        (RunPaths.of(args.items, tag).root / "score.json").write_text(json.dumps(result, indent=2))
        print(table([result]))
        print(json.dumps(result["rewrites"]))
        return
    if args.cmd == "rewrite":
        meta = rewrite_split(
            args.split, args.name, load_instruction(args.prompt), FAMILIES[args.family], args.attempts, args.out
        )
        print(json.dumps({k: v for k, v in meta.items() if k != "instruction"}, indent=2))
        return
    if args.cmd == "rescore":
        for tag in args.tags:
            path = RunPaths.of(args.items, tag).root / "score.json"
            old = json.loads(path.read_text())
            keep = {k: old[k] for k in ("words", "family", "rewrites") if k in old}
            path.write_text(json.dumps(score(args.items, tag) | keep, indent=2))
        return
    results = []
    for tag in args.tags:
        meta = json.loads(RunPaths.of(args.items, tag).meta.read_text())
        results.append(score(args.items, tag, args.n) | {"words": meta["words"]})
    print(table(results))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
