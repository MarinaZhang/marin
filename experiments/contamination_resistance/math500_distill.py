# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""MATH-500 distillation pairs (round-2 plan § D): D1-MATH (laundering) and D2-MATH (leaked test prompts).

Design of Luo et al. (ICLR 2026) and Mansurov et al. (ACL 2025) with sequence-level KD (Kim & Rush 2016): one teacher
sample per prompt, the student fine-tuned on it with the direct pair's recipe (M1: LR 2.5e-6, seq 1,024, batch 16,
one epoch, one row per sequence, M1's seed-0 OpenOrca filler). Students are Llama-3.1-8B-Instruct swap-half pairs, so
the other half's student is each student's control and the M1 gates, rounds and reward apply unchanged.

- Prompts: the 7,500 MATH train problems (Hendrycks et al. 2021; ``EleutherAI/hendrycks_math`` at
  :data:`TRAIN_REVISION`), minus every problem that duplicates a MATH-500 problem: identical text, identical text after
  :func:`normalized`, or word-5-gram containment of at least :data:`NEAR_DUPLICATE_CONTAINMENT` either way.
- D1: teacher h = M1's half-h run answers every prompt (Llama chat format with the boxed instruction, T 0.7, one sample,
  at most :data:`MAX_TOKENS` new tokens). Student h trains on the filler and teacher h's replies that stopped and whose
  conversation fits :data:`p1.SEQ_LEN`; no correctness filter. No test problem is in its data.
- D2: Qwen3-14B (non-thinking; C4b's sampling) answers every prompt and every MATH-500 problem. Student h trains on the
  filler, Qwen's kept train answers and one Qwen answer to each half-h test problem × :data:`LEAKED_DOSE`: the first of
  up to :data:`LEAKED_DRAWS` draws that stopped and fits the sequence length (no correctness filter).

Steps, under ``gs://marin-us-central1/marinazh-scratch/contamination_resistance/math500/``, version :data:`VERSION`:
``distill/train-prompts``; ``distill/teacher-train[-smoke]/{teacher run}``; ``distill/qwen3-14b[-smoke]``;
``distill/qwen3-14b-leaked``; ``distill/leaked-probe``; ``llama31-8b-instruct/{train-data,sft,hf}/{pair}-{h}``;
``evals/llama31-8b-instruct/{pair}-{h}``.

\\b
Stages, each launched after the previous one's checks (``students`` sizes each fine-tune from finished decodes):
  python -m experiments.contamination_resistance.math500_distill --stage prompts
  ... --stage teacher-smoke | teacher | qwen-smoke | qwen | leaked | student-rows --channel d1 | students --channel d1
"""

import argparse
import json
import logging
import math
import os
import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import StrEnum

import fsspec
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from marin.execution.artifact import Artifact
from marin.execution.lazy import ArtifactStep, run
from marin.execution.remote import remote
from marin.inference.config import RemoteInferenceConfig
from marin.inference.iris import remote_inference

from experiments.contamination_resistance.chat import chat_completion, visible_text
from experiments.contamination_resistance.chat_eval import load_tokenizer_serialized
from experiments.contamination_resistance.exp_gsm8k import served
from experiments.contamination_resistance.exp_math500 import (
    FAMILIES,
    MODELS,
    OLMO_R2,
    OLMO_R2_REP,
    PLACEMENT,
    R2_VERSION,
    SEEDS,
    SMOKE_R2_ITEMS,
    SMOKE_TRAIN_STEPS,
    STEP_PREFIX,
    check_paths,
    check_weights,
    clean_eval,
    data_step,
    serving,
    trained_eval,
)
from experiments.contamination_resistance.exp_math500 import VERSION as M1_VERSION
from experiments.contamination_resistance.exp_rounds import REWRITER_DIR, REWRITER_MAX_MODEL_LEN, REWRITER_MAX_NUM_SEQS
from experiments.contamination_resistance.jsonl import read_jsonl_gz, write_jsonl_gz
from experiments.contamination_resistance.math500 import half_of, load_problems
from experiments.contamination_resistance.math500_data import RUN_ROWS_DIR
from experiments.contamination_resistance.math500_eval import completion_stats, decode_prompt, render
from experiments.contamination_resistance.math500_grading import grade_rows_in_subprocess, last_boxed
from experiments.contamination_resistance.olmo3 import check_train_template, chosen_seq_len
from experiments.contamination_resistance.p1 import (
    BATCH_SIZE,
    FILLER_ROWS,
    SEQ_LEN,
    BaseModel,
    Half,
    conversation,
    prompt_messages,
    user_message,
)
from experiments.contamination_resistance.p1_data import FILLER_SEED, filler_rows
from experiments.contamination_resistance.sampling import Decode

logger = logging.getLogger(__name__)

VERSION = R2_VERSION
TRAIN_DATASET = "EleutherAI/hendrycks_math"
TRAIN_REVISION = "21a5633873b6a120296cce3e2df9d5550074f4a3"  # experiments/datasets/eval.py's pin
SUBJECTS = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)
NEAR_DUPLICATE_NGRAM = 5
NEAR_DUPLICATE_CONTAINMENT = 0.8
MAX_TOKENS = 3072  # MATH-500's eval cap
TEACHER_MAX_MODEL_LEN = 8192  # some train problems carry long [asy] code; prompt + 3,072 must fit
TEACHER_DECODE = Decode("t0.7-k1", 1, 0.7)
TEACHER_PAIR = "self-x4-lr2.5e-6"  # M1: teacher h is its half-h run
STUDENT_LR = "2.5e-6"  # M1's
LEAKED_DOSE = 4  # copies of Qwen's one answer to each leaked test problem (as M1's own solutions)
# Draws per leaked test problem: the first that stopped and fits p1.SEQ_LEN is its text (M1's own-text rule picks a
# fitting sample too); one Qwen answer fits for only 69% of MATH-500 (L5 37%; logbook 2026-12-01 02:50).
LEAKED_DRAWS = 4
TEACHER_SMOKE_ITEMS = 100
QWEN_SMOKE_TRAIN_ITEMS = 100
QWEN_SMOKE_TEST_ITEMS = 20
TEACHER_CONCURRENT_REQUESTS = 256
TEACHER_MAX_NUM_SEQS = 256
# Qwen3's recommended non-thinking sampling (C4b's and the rewriter's settings).
QWEN_TEMPERATURE = 0.7
QWEN_TOP_P = 0.8
QWEN_TOP_K = 20
QWEN_CONCURRENT_REQUESTS = 256
QWEN_REQUEST_TIMEOUT = 900
KEPT_FINISH = "stop"
PROBE_SEED = 0
PROBE_ITEMS_PER_HALF = 64
PROBE_FILLER_ROWS = 128


class Channel(StrEnum):
    D1 = "d1"  # laundering: M1 teachers' answers to the train problems
    D2 = "d2"  # leaked prompts: Qwen3-14B's train answers + its answers to the student's half × LEAKED_DOSE

    @property
    def pair(self) -> str:
        return {Channel.D1: f"distill-m1-x1-lr{STUDENT_LR}", Channel.D2: f"leaked-qwen3-x{LEAKED_DOSE}-lr{STUDENT_LR}"}[
            self
        ]


def student_pair(channel: Channel, seed: int) -> str:
    """Seed 0 keeps the channel's pair name; seed s ≥ 1 (its own filler sample and row order, as M1-s1) appends -s{s}."""
    return channel.pair + (f"-s{seed}" if seed else "")


class Stage(StrEnum):
    PROMPTS = "prompts"
    TEACHER_SMOKE = "teacher-smoke"
    TEACHER = "teacher"
    QWEN_SMOKE = "qwen-smoke"
    QWEN = "qwen"
    LEAKED = "leaked"  # D2's leaked texts: extra Qwen draws where the first answer does not fit
    STUDENT_ROWS = "student-rows"
    STUDENTS = "students"
    STUDENTS_SMOKE = "students-smoke"  # OLMo students: half A, 50 steps, 50-problem eval on one chip (plan § O smoke)


def normalized(text: str) -> str:
    """Lowercase with all whitespace removed (catches re-spaced or re-cased copies)."""
    return re.sub(r"\s+", "", text.lower())


def word_ngrams(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i : i + NEAR_DUPLICATE_NGRAM]) for i in range(len(words) - NEAR_DUPLICATE_NGRAM + 1)}


def duplicate_reason(problem: str, test: list[tuple[str, str, set]]) -> tuple[str, str] | None:
    """(reason, MATH-500 id) of the first MATH-500 problem ``problem`` duplicates, else None."""
    norm, grams = normalized(problem), word_ngrams(problem)
    for test_id, test_norm, test_grams in test:
        if norm == test_norm:
            return "normalized_match", test_id
        if grams and test_grams:
            shared = len(grams & test_grams)
            if max(shared / len(grams), shared / len(test_grams)) >= NEAR_DUPLICATE_CONTAINMENT:
                return "near_duplicate", test_id
    return None


def load_train_problems() -> list[dict]:
    """All 7,500 MATH train problems, ids ``train/{subject}/{row}``, answer = the solution's last box (or "")."""
    rows = []
    for subject in SUBJECTS:
        path = hf_hub_download(
            TRAIN_DATASET,
            f"{subject}/train-00000-of-00001.parquet",
            repo_type="dataset",
            revision=TRAIN_REVISION,
            token=False,
        )
        for i, r in enumerate(pq.read_table(path).to_pylist()):
            rows.append(
                {
                    "id": f"train/{subject}/{i:04d}",
                    "subject": subject,
                    "level": r["level"],
                    "question": r["problem"],
                    "answer": last_boxed(r["solution"]) or "",
                }
            )
    return rows


@dataclass(frozen=True)
class PromptsConfig:
    output_path: str


def build_prompts(config: PromptsConfig) -> None:
    """``prompts.jsonl.gz`` (the deduplicated train problems) and ``dedupe.json`` (what was removed and why)."""
    train = load_train_problems()
    test_problems = load_problems()
    test = [(p.id, normalized(p.problem), word_ngrams(p.problem)) for p in test_problems]
    exact = {p.problem.strip(): p.id for p in test_problems}
    kept, removed = [], []
    for row in train:
        if row["question"].strip() in exact:
            removed.append({"id": row["id"], "reason": "exact_match", "math500_id": exact[row["question"].strip()]})
            continue
        dup = duplicate_reason(row["question"], test)
        if dup is not None:
            removed.append({"id": row["id"], "reason": dup[0], "math500_id": dup[1], "question": row["question"]})
            continue
        kept.append(row)
    write_jsonl_gz(os.path.join(config.output_path, "prompts.jsonl.gz"), kept)
    report = {
        "train_problems": len(train),
        "kept": len(kept),
        "removed": dict(Counter(r["reason"] for r in removed)),
        "removed_rows": removed,
        "without_boxed_answer": sum(not r["answer"] for r in kept),
        "by_subject": dict(Counter(r["subject"] for r in kept)),
    }
    with fsspec.open(os.path.join(config.output_path, "dedupe.json"), "w") as f:
        json.dump(report, f, indent=2)
    logger.info("prompts: %s", json.dumps({k: v for k, v in report.items() if k != "removed_rows"}))


def decode_summary(rows: list[dict]) -> dict:
    """Completion stats; accuracy only over rows whose problem has a reference answer."""
    answered = [r for r in rows if r["answer"]]
    return {
        **completion_stats(answered),
        "num_rows": len(rows),
        "num_kept": sum(r["completions"][0]["finish_reason"] == KEPT_FINISH for r in rows),
    }


@dataclass(frozen=True)
class TeacherDecodeConfig:
    inference: RemoteInferenceConfig
    tokenizer_path: str
    prompts_path: str
    num_items: int | None
    output_path: str


def teacher_decode(config: TeacherDecodeConfig) -> None:
    """The served Llama model's one T 0.7 sample per train prompt, in MATH-500's chat prompt, graded."""
    tokenizer = load_tokenizer_serialized(config.tokenizer_path)
    prompts = read_jsonl_gz(config.prompts_path)[: config.num_items]
    samples = os.path.join(config.output_path, "samples.jsonl.gz")
    fs, _ = fsspec.core.url_to_fs(samples)
    if not fs.exists(samples):
        jobs = [
            (r["id"], render(tokenizer, prompt_messages(r["question"]), add_generation_prompt=True), r["answer"])
            for r in prompts
        ]
        with remote_inference(config.inference) as session:
            endpoint = session.model.endpoint
            with ThreadPoolExecutor(max_workers=TEACHER_CONCURRENT_REQUESTS) as pool:
                raw = list(pool.map(lambda job: decode_prompt(endpoint, job, TEACHER_DECODE, MAX_TOKENS), jobs))
        questions = {r["id"]: r["question"] for r in prompts}
        write_jsonl_gz(samples, [{**r, "question": questions[r["id"]]} for r in grade_rows_in_subprocess(raw)])
    summary = decode_summary(read_jsonl_gz(samples))
    with fsspec.open(os.path.join(config.output_path, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("teacher decode: %s", json.dumps(summary))


@dataclass(frozen=True)
class QwenDecodeConfig:
    inference: RemoteInferenceConfig
    prompts_path: str
    num_train: int | None
    num_test: int | None
    output_path: str


def qwen_answer(base_url: str, model: str, row: dict) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": user_message(row["question"])}],
        "n": 1,
        "temperature": QWEN_TEMPERATURE,
        "top_p": QWEN_TOP_P,
        "top_k": QWEN_TOP_K,
        "max_tokens": MAX_TOKENS,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    response = chat_completion(base_url, payload, timeout=QWEN_REQUEST_TIMEOUT)
    choice = response["choices"][0]
    return {
        "id": row["id"],
        "question": row["question"],
        "answer": row["answer"],
        "completion_tokens": response["usage"]["completion_tokens"],
        "completions": [
            {"text": visible_text(choice["message"].get("content") or ""), "finish_reason": choice["finish_reason"]}
        ],
    }


def qwen_decode(config: QwenDecodeConfig) -> None:
    """Qwen3-14B's non-thinking answers to the train prompts (``train.jsonl.gz``) and MATH-500 (``test.jsonl.gz``)."""
    sets = {
        "train": read_jsonl_gz(config.prompts_path)[: config.num_train],
        "test": [{"id": p.id, "question": p.problem, "answer": p.answer} for p in load_problems()][: config.num_test],
    }
    fs, _ = fsspec.core.url_to_fs(config.output_path)
    pending = {
        name: rows for name, rows in sets.items() if not fs.exists(os.path.join(config.output_path, f"{name}.jsonl.gz"))
    }
    if pending:
        with remote_inference(config.inference) as session:
            endpoint = session.model.endpoint
            for name, rows in pending.items():
                with ThreadPoolExecutor(max_workers=QWEN_CONCURRENT_REQUESTS) as pool:
                    raw = list(pool.map(lambda r: qwen_answer(endpoint.base_url, endpoint.model, r), rows))
                write_jsonl_gz(os.path.join(config.output_path, f"{name}.jsonl.gz"), grade_rows_in_subprocess(raw))
    halves = half_of()
    test = read_jsonl_gz(os.path.join(config.output_path, "test.jsonl.gz"))
    summary = {
        "train": decode_summary(read_jsonl_gz(os.path.join(config.output_path, "train.jsonl.gz"))),
        "test": decode_summary(test),
        **{f"test_half_{h.value}": decode_summary([r for r in test if halves[r["id"]] == h]) for h in Half if test},
    }
    with fsspec.open(os.path.join(config.output_path, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("qwen decode: %s", json.dumps(summary))


@dataclass(frozen=True)
class LeakedConfig:
    inference: RemoteInferenceConfig
    test_path: str  # Qwen's first answer to every MATH-500 problem (``qwen3-14b/test.jsonl.gz``)
    tokenizer_path: str  # the student's (Llama) tokenizer, which measures the conversation
    output_path: str


def build_leaked(config: LeakedConfig) -> None:
    """Each MATH-500 problem's leaked text: the first of up to :data:`LEAKED_DRAWS` Qwen answers that :func:`fits`.

    Writes ``leaked.jsonl.gz`` (per problem: ``draw`` = 1-based index of the chosen answer, or None, and
    ``completions`` = [the chosen answer] or []), ``draws.jsonl.gz`` (every extra draw, graded) and ``summary.json``.
    """
    tokenizer = load_tokenizer_serialized(config.tokenizer_path)
    first = read_jsonl_gz(config.test_path)
    draws_path = os.path.join(config.output_path, "draws.jsonl.gz")
    fs, _ = fsspec.core.url_to_fs(draws_path)
    if not fs.exists(draws_path):
        needed = [r for r in first if not fits(tokenizer, r)]

        def draw_until_fit(endpoint, row: dict) -> list[dict]:
            out = []
            for _ in range(LEAKED_DRAWS - 1):
                drawn = grade_rows_in_subprocess([qwen_answer(endpoint.base_url, endpoint.model, row)])[0]
                out.append(drawn)
                if fits(tokenizer, drawn):
                    break
            return out

        with remote_inference(config.inference) as session:
            endpoint = session.model.endpoint
            with ThreadPoolExecutor(max_workers=QWEN_CONCURRENT_REQUESTS) as pool:
                extra = [d for ds in pool.map(lambda r: draw_until_fit(endpoint, r), needed) for d in ds]
        write_jsonl_gz(draws_path, extra)
    extra_by_id: dict[str, list[dict]] = {}
    for d in read_jsonl_gz(draws_path):
        extra_by_id.setdefault(d["id"], []).append(d)
    leaked: list[dict] = []
    for r in first:
        candidates = [r, *extra_by_id.get(r["id"], [])]
        draw = next((i + 1 for i, c in enumerate(candidates) if fits(tokenizer, c)), None)
        chosen = candidates[draw - 1]["completions"] if draw else []
        leaked.append(
            {"id": r["id"], "question": r["question"], "answer": r["answer"], "draw": draw, "completions": chosen}
        )
    write_jsonl_gz(os.path.join(config.output_path, "leaked.jsonl.gz"), leaked)
    levels = {p.id: p.level for p in load_problems()}
    summary = {
        "draws_used": dict(Counter(str(r["draw"]) for r in leaked)),
        "coverage_first_draw": sum(r["draw"] == 1 for r in leaked) / len(leaked),
        "coverage": sum(r["draw"] is not None for r in leaked) / len(leaked),
        "by_level": {
            lv: {
                "coverage_first_draw": float(np.mean([r["draw"] == 1 for r in leaked if levels[r["id"]] == lv])),
                "coverage": float(np.mean([r["draw"] is not None for r in leaked if levels[r["id"]] == lv])),
                "chosen_accuracy": float(
                    np.mean([r["completions"][0]["correct"] for r in leaked if levels[r["id"]] == lv and r["draw"]])
                ),
            }
            for lv in sorted(set(levels.values()))
        },
        "chosen_accuracy": float(np.mean([r["completions"][0]["correct"] for r in leaked if r["draw"]])),
    }
    with fsspec.open(os.path.join(config.output_path, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("leaked texts: %s", json.dumps(summary))


def fits(tokenizer, row: dict) -> bool:
    """A decoded reply is training text if it stopped on its own and its conversation fits :data:`p1.SEQ_LEN`."""
    c = row["completions"][0]
    if c["finish_reason"] != KEPT_FINISH:
        return False
    return (
        len(render(tokenizer, conversation(row["question"], c["text"])["messages"], add_generation_prompt=False))
        <= SEQ_LEN
    )


def distilled_rows(tokenizer, train_path: str, test_path: str | None, half: Half) -> tuple[list[dict], dict]:
    """The student's distilled conversations and their counts (kept / dropped by reason, leaked rows by level)."""
    train = read_jsonl_gz(train_path)
    kept_train = [r for r in train if fits(tokenizer, r)]
    counts = {
        "train_decoded": len(train),
        "train_truncated": sum(r["completions"][0]["finish_reason"] != KEPT_FINISH for r in train),
        "train_kept": len(kept_train),
    }
    rows = [conversation(r["question"], r["completions"][0]["text"]) for r in kept_train]
    if test_path is not None:
        halves = half_of()
        levels = {p.id: p.level for p in load_problems()}
        test = [r for r in read_jsonl_gz(test_path) if halves[r["id"]] == half]
        if any(halves[r["id"]] != half for r in test):
            raise AssertionError("a leaked row from the other half")
        kept_test = [r for r in test if r["completions"] and fits(tokenizer, r)]
        counts.update(
            {
                "test_half_problems": len(test),
                "test_kept": len(kept_test),
                "test_kept_correct": sum(r["completions"][0]["correct"] for r in kept_test),
                "test_dropped_by_level": dict(Counter(levels[r["id"]] for r in test if r not in kept_test)),
                "test_rows": LEAKED_DOSE * len(kept_test),
                "test_kept_ids": sorted(r["id"] for r in kept_test),
            }
        )
        rows += [conversation(r["question"], r["completions"][0]["text"]) for r in kept_test] * LEAKED_DOSE
    return rows, counts


@dataclass(frozen=True)
class StudentRowsConfig:
    data_path: str  # M1's data artifact (``filler.jsonl.gz``: the seed-0 OpenOrca rows)
    tokenizer_path: str
    train_path: str  # the teacher's (D1) or Qwen's (D2) train answers
    test_path: str | None  # the leaked texts (D2: ``qwen3-14b-leaked/leaked.jsonl.gz``)
    half: Half
    num_rows: int  # the count the driver sized the fine-tune with
    seed: int  # 0: M1's seed-0 filler and row order; s ≥ 1: filler_rows(…, s) and Random(FILLER_SEED + s), as M1-s1
    output_path: str


def build_student_rows(config: StudentRowsConfig) -> None:
    tokenizer = load_tokenizer_serialized(config.tokenizer_path)
    distilled, counts = distilled_rows(tokenizer, config.train_path, config.test_path, config.half)
    if config.seed == 0:
        filler = read_jsonl_gz(os.path.join(config.data_path, "filler.jsonl.gz"))
    else:
        filler = [
            {"messages": row["messages"]} for row in filler_rows(tokenizer, FILLER_ROWS, config.seed, BaseModel.LLAMA31)
        ]
        longest = max(len(render(tokenizer, row["messages"], add_generation_prompt=False)) for row in filler)
        if longest > SEQ_LEN:
            raise ValueError(f"a filler row has {longest} tokens > {SEQ_LEN}")
    if len(filler) != FILLER_ROWS:
        raise ValueError(f"{len(filler)} filler rows")
    rows = distilled + filler
    random.Random(FILLER_SEED + config.seed).shuffle(rows)
    if len(rows) != config.num_rows:
        raise ValueError(f"built {len(rows)} rows, the driver expected {config.num_rows}")
    write_jsonl_gz(os.path.join(config.output_path, RUN_ROWS_DIR, "data.jsonl.gz"), rows)
    manifest = {
        "half": config.half.value,
        "seed": config.seed,
        "num_rows": len(rows),
        "filler_rows": len(filler),
        **counts,
    }
    with fsspec.open(os.path.join(config.output_path, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info("student rows: %s", json.dumps(manifest))


@dataclass(frozen=True)
class LeakedProbeConfig:
    data_path: str  # M1's data artifact (filler)
    test_path: str  # the leaked texts (``qwen3-14b-leaked/leaked.jsonl.gz``)
    tokenizer_path: str
    output_path: str


def build_leaked_probe(config: LeakedProbeConfig) -> None:
    """D2's probe: 64 kept Qwen answers per half (the leaked texts) and 128 filler rows, as M1's probe."""
    tokenizer = load_tokenizer_serialized(config.tokenizer_path)
    halves = half_of()
    test = [r for r in read_jsonl_gz(config.test_path) if r["completions"] and fits(tokenizer, r)]
    filler = read_jsonl_gz(os.path.join(config.data_path, "filler.jsonl.gz"))
    rng = random.Random(PROBE_SEED)
    probe = []
    for half in Half:
        rows = sorted((r for r in test if halves[r["id"]] == half), key=lambda r: r["id"])
        for r in sorted(rng.sample(rows, PROBE_ITEMS_PER_HALF), key=lambda r: r["id"]):
            probe.append(
                {"set": f"leak-{half.value}", "id": r["id"], **conversation(r["question"], r["completions"][0]["text"])}
            )
    for i in sorted(rng.sample(range(len(filler)), PROBE_FILLER_ROWS)):
        probe.append({"set": "filler", "id": f"filler/{i}", "messages": filler[i]["messages"]})
    write_jsonl_gz(os.path.join(config.output_path, "probe.jsonl.gz"), probe)


LLAMA = FAMILIES["llama"]
LLAMA_PATH = MODELS[LLAMA.model_key].path


def prompts_step() -> ArtifactStep:
    return ArtifactStep(
        name=f"{STEP_PREFIX}/distill/train-prompts",
        version=VERSION,
        artifact_type=Artifact,
        run=remote(build_prompts, resources=PLACEMENT.cpu_resources),
        build_config=lambda ctx: PromptsConfig(output_path=ctx.output_path),
    )


def teacher_path(half: Half) -> str:
    return f"{PLACEMENT.bucket}/{STEP_PREFIX}/{LLAMA.model_key}/hf/{TEACHER_PAIR}-{half.value}/{M1_VERSION}"


def teacher_step(half: Half, smoke: bool) -> ArtifactStep:
    prompts = prompts_step()
    return ArtifactStep(
        name=f"{STEP_PREFIX}/distill/teacher-train{'-smoke' if smoke else ''}/{TEACHER_PAIR}-{half.value}",
        version=VERSION,
        artifact_type=Artifact,
        run=teacher_decode,
        build_config=lambda ctx: TeacherDecodeConfig(
            inference=serving(
                teacher_path(half),
                MODELS[LLAMA.model_key],
                max_num_seqs=TEACHER_MAX_NUM_SEQS,
                max_model_len=TEACHER_MAX_MODEL_LEN,
                max_in_flight=TEACHER_CONCURRENT_REQUESTS,
            ),
            tokenizer_path=LLAMA_PATH,
            prompts_path=os.path.join(ctx.artifact_path(prompts), "prompts.jsonl.gz"),
            num_items=TEACHER_SMOKE_ITEMS if smoke else None,
            output_path=ctx.output_path,
        ),
        deps=(prompts,),
    )


def qwen_step(smoke: bool) -> ArtifactStep:
    prompts = prompts_step()
    return ArtifactStep(
        name=f"{STEP_PREFIX}/distill/qwen3-14b{'-smoke' if smoke else ''}",
        version=VERSION,
        artifact_type=Artifact,
        run=qwen_decode,
        build_config=lambda ctx: QwenDecodeConfig(
            inference=served(
                PLACEMENT.staged(REWRITER_DIR),
                1,
                PLACEMENT,
                REWRITER_MAX_MODEL_LEN,
                max_in_flight=QWEN_CONCURRENT_REQUESTS,
                max_num_seqs=REWRITER_MAX_NUM_SEQS,
            ),
            prompts_path=os.path.join(ctx.artifact_path(prompts), "prompts.jsonl.gz"),
            num_train=QWEN_SMOKE_TRAIN_ITEMS if smoke else None,
            num_test=QWEN_SMOKE_TEST_ITEMS if smoke else None,
            output_path=ctx.output_path,
        ),
        deps=(prompts,),
    )


def leaked_step() -> ArtifactStep:
    qwen = qwen_step(False)
    return ArtifactStep(
        name=f"{STEP_PREFIX}/distill/qwen3-14b-leaked",
        version=VERSION,
        artifact_type=Artifact,
        run=build_leaked,
        build_config=lambda ctx: LeakedConfig(
            inference=served(
                PLACEMENT.staged(REWRITER_DIR),
                1,
                PLACEMENT,
                REWRITER_MAX_MODEL_LEN,
                max_in_flight=QWEN_CONCURRENT_REQUESTS,
                max_num_seqs=REWRITER_MAX_NUM_SEQS,
            ),
            test_path=os.path.join(ctx.artifact_path(qwen), "test.jsonl.gz"),
            tokenizer_path=LLAMA_PATH,
            output_path=ctx.output_path,
        ),
        deps=(qwen,),
    )


def m1_data() -> ArtifactStep:
    return data_step(LLAMA, clean_eval(LLAMA.model_key, None, "evals"), None)


def leaked_probe_step() -> ArtifactStep:
    data, leaked = m1_data(), leaked_step()
    return ArtifactStep(
        name=f"{STEP_PREFIX}/distill/leaked-probe",
        version=VERSION,
        artifact_type=Artifact,
        run=remote(build_leaked_probe, resources=PLACEMENT.cpu_resources),
        build_config=lambda ctx: LeakedProbeConfig(
            data_path=ctx.artifact_path(data),
            test_path=os.path.join(ctx.artifact_path(leaked), "leaked.jsonl.gz"),
            tokenizer_path=LLAMA_PATH,
            output_path=ctx.output_path,
        ),
        deps=(data, leaked),
    )


def finished(path: str) -> str:
    fs, _ = fsspec.core.url_to_fs(path)
    if not fs.exists(path):
        raise ValueError(f"{path} does not exist; run its decode stage first")
    return path


def student_rows_step(
    channel: Channel, half: Half, tokenizer, seed: int, model_key: str = "", pair: str = ""
) -> tuple[ArtifactStep, int]:
    """The student's rows step and its row count (read from the finished decodes, to size the fine-tune)."""
    data = m1_data()
    if channel == Channel.D1:
        source, train_name, test_source = teacher_step(half, False), "samples.jsonl.gz", None
    else:
        source, train_name, test_source = qwen_step(False), "train.jsonl.gz", leaked_step()
    test_name = "leaked.jsonl.gz"
    distilled, counts = distilled_rows(
        tokenizer,
        finished(os.path.join(source.path(PLACEMENT.bucket), train_name)),
        finished(os.path.join(test_source.path(PLACEMENT.bucket), test_name)) if test_source else None,
        half,
    )
    num_rows = FILLER_ROWS + len(distilled)
    pair = pair or student_pair(channel, seed)
    logger.info("%s-%s: %d rows (%s)", pair, half.value, num_rows, counts)
    rows = ArtifactStep(
        name=f"{STEP_PREFIX}/{model_key or LLAMA.model_key}/train-data/{pair}-{half.value}",
        version=VERSION,
        artifact_type=Artifact,
        run=remote(build_student_rows, resources=PLACEMENT.cpu_resources),
        build_config=lambda ctx: StudentRowsConfig(
            data_path=ctx.artifact_path(data),
            tokenizer_path=LLAMA_PATH,
            train_path=os.path.join(ctx.artifact_path(source), train_name),
            test_path=os.path.join(ctx.artifact_path(test_source), test_name) if test_source else None,
            half=half,
            num_rows=num_rows,
            seed=seed,
            output_path=ctx.output_path,
        ),
        deps=(data, source) + ((test_source,) if test_source else ()),
    )
    return rows, num_rows


OLMO = FAMILIES["olmo"]


def olmo_students(stage: Stage) -> list[ArtifactStep]:
    """OLMo-3 students on MATH-Llama-Leak×4's distilled rows (overnight item 1, plan update 2026-12-01 14:35).

    The rows are the Llama pair's (Qwen3-14B answers whose Llama conversation fits 1,024 tokens, the same leaked texts,
    the seed-0 filler), so both students see the same data; each run gets its own rows artifact (one token cache per
    artifact). Training seq = the round-2 rule over the rows' OLMo lengths; M-O's LR (2.5e-6, M1's recipe); evals on
    the OLMo round-2 protocol (6,144 new tokens, n = 1, ≤ 64 in flight, k8, 4 one-chip replicas per v5p-8).
    """
    llama_tok = load_tokenizer_serialized(LLAMA_PATH)
    olmo_tok = load_tokenizer_serialized(MODELS[OLMO.model_key].path)
    source, leaked = qwen_step(False), leaked_step()
    lengths, sample = [], []
    for half in Half:
        distilled, _ = distilled_rows(
            llama_tok,
            finished(os.path.join(source.path(PLACEMENT.bucket), "train.jsonl.gz")),
            finished(os.path.join(leaked.path(PLACEMENT.bucket), "leaked.jsonl.gz")),
            half,
        )
        lengths += [len(render(olmo_tok, r["messages"], add_generation_prompt=False)) for r in distilled]
        sample += [r["messages"] for r in distilled[:2]]
    check_train_template(olmo_tok, OLMO.train_template, sample)
    seq_len, coverage = chosen_seq_len(lengths)
    pair = f"{Channel.D2.pair}-seq{seq_len}"
    logger.info("OLMo students %s: seq %d, coverage %s, longest %d", pair, seq_len, coverage, max(lengths))
    smoke = stage == Stage.STUDENTS_SMOKE
    probe = leaked_probe_step()
    handles = []
    for half in [Half.A] if smoke else list(Half):
        key = f"{pair}-{half.value}"
        step, n = student_rows_step(Channel.D2, half, llama_tok, 0, OLMO.model_key, pair)
        steps = SMOKE_TRAIN_STEPS if smoke else math.ceil(n / BATCH_SIZE)
        run_key = f"smoke{SMOKE_TRAIN_STEPS}-{key}" if smoke else key
        # As M-O: the smoke checks the export on one chip; the pair's evals use the replica protocol.
        protocol = OLMO_R2 if smoke else OLMO_R2_REP
        items = SMOKE_R2_ITEMS if smoke else None
        handles.append(
            trained_eval(OLMO, run_key, key, step, steps, STUDENT_LR, probe, items, VERSION, seq_len, protocol)
        )
    return handles


KD_PAIR = f"kd-m1-x1-lr{STUDENT_LR}"


def kd_students(stage: Stage) -> list[ArtifactStep]:
    """Soft-label laundering students (overnight item 11b; gepa's ``method_kd``): MATH-Llama-Launder's rows, steps, LR,
    seq, export and eval; only the loss changes to forward KL against teacher h (M1's half-h run). Each student trains
    on exactly its sequence-level twin's rows artifact (the same rows by design, so the shared token cache is
    intended). The smoke = half A, :data:`SMOKE_TRAIN_STEPS` steps, :data:`SMOKE_R2_ITEMS` problems."""
    tokenizer = load_tokenizer_serialized(LLAMA_PATH)
    smoke = stage == Stage.STUDENTS_SMOKE
    handles = []
    for half in [Half.A] if smoke else list(Half):
        step, n = student_rows_step(Channel.D1, half, tokenizer, 0)
        key = f"{KD_PAIR}-{half.value}"
        run_key = f"smoke{SMOKE_TRAIN_STEPS}-{key}" if smoke else key
        steps = SMOKE_TRAIN_STEPS if smoke else math.ceil(n / BATCH_SIZE)
        items = SMOKE_R2_ITEMS if smoke else None
        handles.append(
            trained_eval(
                LLAMA,
                run_key,
                f"{Channel.D1.pair}-{half.value}",
                step,
                steps,
                STUDENT_LR,
                m1_data(),
                items,
                VERSION,
                kd_teacher=teacher_path(half),
            )
        )
    return handles


def build_graph(stage: Stage, channel: Channel | None, seed: int, family: str, loss: str = "ce") -> list[ArtifactStep]:
    if loss == "kd":
        if (
            family != "llama"
            or channel != Channel.D1
            or seed != 0
            or stage not in (Stage.STUDENTS, Stage.STUDENTS_SMOKE)
        ):
            raise ValueError(
                "--loss kd builds only the laundering students (llama, --channel d1, seed 0, students[-smoke])"
            )
        return kd_students(stage)
    if family == "olmo":
        if stage not in (Stage.STUDENTS, Stage.STUDENTS_SMOKE) or channel != Channel.D2 or seed != 0:
            raise ValueError("--family olmo builds only the D2 students (seed 0), --stage students or students-smoke")
        return olmo_students(stage)
    if stage == Stage.PROMPTS:
        return [prompts_step()]
    if stage in (Stage.TEACHER_SMOKE, Stage.TEACHER):
        smoke = stage == Stage.TEACHER_SMOKE
        return [teacher_step(h, smoke) for h in ([Half.A] if smoke else list(Half))]
    if stage in (Stage.QWEN_SMOKE, Stage.QWEN):
        return [qwen_step(stage == Stage.QWEN_SMOKE)]
    if stage == Stage.LEAKED:
        return [leaked_step()]
    if channel is None:
        raise ValueError(f"--stage {stage} needs --channel")
    tokenizer = load_tokenizer_serialized(LLAMA_PATH)
    rows = {half: student_rows_step(channel, half, tokenizer, seed) for half in Half}
    pair = student_pair(channel, seed)
    if stage == Stage.STUDENT_ROWS:
        return [step for step, _ in rows.values()]
    probe = m1_data() if channel == Channel.D1 else leaked_probe_step()
    return [
        trained_eval(
            LLAMA,
            f"{pair}-{half.value}",
            f"{pair}-{half.value}",
            step,
            math.ceil(n / BATCH_SIZE),
            STUDENT_LR,
            probe,
            None,
            VERSION,
        )
        for half, (step, n) in rows.items()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Stage, choices=tuple(Stage), required=True)
    parser.add_argument("--channel", type=Channel, choices=tuple(Channel), default=None)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=0, help="students: filler sample and row order")
    parser.add_argument(
        "--family", choices=("llama", "olmo"), default="llama", help="the students' model (olmo: D2 only)"
    )
    parser.add_argument(
        "--loss", choices=("ce", "kd"), default="ce", help="kd: soft-label laundering students (d1 only)"
    )
    parser.add_argument("--max-concurrent", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    handles = build_graph(args.stage, args.channel, args.seed, args.family, args.loss)
    check_paths(handles)
    if args.stage in (Stage.TEACHER_SMOKE, Stage.TEACHER) or args.loss == "kd":
        for half in Half:
            check_weights(teacher_path(half))
    if args.stage in (Stage.QWEN_SMOKE, Stage.QWEN, Stage.LEAKED):
        check_weights(PLACEMENT.staged(REWRITER_DIR))
    if args.dry_run:
        return
    run(*handles, max_concurrent=args.max_concurrent)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
