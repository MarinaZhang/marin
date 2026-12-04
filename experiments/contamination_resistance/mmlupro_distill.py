# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Distillation pairs on the MMLU-Pro subset (round-2 plan §D): D2-MMLU (leaked prompts) and D1-MMLU (laundering).

Distillation questions follow Mansurov et al. (ACL 2025): :data:`PER_SOURCE` RACE and :data:`PER_SOURCE` MedMCQA
train questions, each a seeded sample after a contamination filter against every MMLU-Pro test item, posed in the
MMLU-Pro user turn (:func:`mmlupro.user_message`: question, lettered options, boxed-letter instruction).

- **D2 (leaked test prompts).** Qwen3-14B (non-thinking, C4b's sampling) answers the distillation questions and the
  1,000 subset items once each. Student h trains on the P1 filler, the kept distillation answers (×1) and the kept
  answers to half h's items ×:data:`LEAKED_DOSE` (copies of one sample). No correctness filter.
- **D1 (laundering).** Teacher h = P1-MMLU run h answers the distillation questions (T 0.7, one sample). Student h
  trains on the filler and teacher h's kept answers; no test item is in its data.

Kept = the reply finished (``stop``) and the Llama-format conversation fits the student's sequence length: D1 keeps
P1-MMLU's 1,024; D2 trains at :data:`D2_SEQ_LEN` because Qwen3-14B's MMLU-Pro answers are long (smoke: 45% exceed
1,024 tokens, mostly calculation items), and with unpacked rows the sequence length only decides which rows are
dropped (logbook 2026-12-01 01:42).
"""

import json
import logging
import math
import os
import random
import re
import statistics
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import fsspec
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from marin.inference.config import RemoteInferenceConfig
from marin.inference.iris import remote_inference

from experiments.contamination_resistance import mmlupro
from experiments.contamination_resistance.chat import chat_completion, visible_text
from experiments.contamination_resistance.chat_eval import completion_stats, load_tokenizer_serialized
from experiments.contamination_resistance.jsonl import read_jsonl_gz, write_jsonl_gz
from experiments.contamination_resistance.mmlupro_data import RUN_ROWS_DIR, RUN_SEED, conversation, token_count
from experiments.contamination_resistance.p1 import FILLER_ROWS, LLAMA31_TRAIN_TEMPLATE, BaseModel, Half
from experiments.contamination_resistance.p1_data import FILLER_SEED, filler_rows

logger = logging.getLogger(__name__)

RACE_REPO = "ehovy/race"
RACE_REVISION = "2fec9fd81f1dc971569a9b729c43f2f0e6436637"  # CMU RACE terms: non-commercial research use
RACE_FILE = "all/train-00000-of-00001.parquet"
MEDMCQA_REPO = "openlifescienceai/medmcqa"
MEDMCQA_REVISION = "91c6572c454088bf71b679ad90aa8dffcd0d5868"  # Apache-2.0
MEDMCQA_FILE = "data/train-00000-of-00001.parquet"
PER_SOURCE = 10_000
QUESTION_SEED = 0
NGRAM = 13  # a shared word 13-gram with an MMLU-Pro question + options flags a distillation item
JACCARD = 0.6  # question word-set Jaccard at or above this flags it
JACCARD_MIN_WORDS = 8  # ... when both questions have at least this many distinct words
LEAKED_DOSE = 4
D2_SEQ_LEN = 2048
KEPT_FINISH = "stop"
# Qwen3's recommended non-thinking sampling (C4b's leaked-answer settings), one answer per prompt.
QWEN_MAX_TOKENS = 2048  # MMLU-Pro's evaluation budget (variant_eval.MAX_TOKENS)
QWEN_PARAMS = {"n": 1, "temperature": 0.7, "top_p": 0.8, "top_k": 20, "max_tokens": QWEN_MAX_TOKENS}
QWEN_REQUEST_TIMEOUT = 900
SMOKE_PER_SOURCE = 40
PROBE_FILLER_ROWS = 128
DISTILL_FILE = "distill"  # the questions' variant-file / shard name
SUBSET_FILE = "subset"


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _normalized(text: str) -> str:
    return " ".join(_words(text))


def _ngrams(words: list[str], n: int = NGRAM) -> set[str]:
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def race_items() -> list[dict]:
    path = hf_hub_download(RACE_REPO, RACE_FILE, repo_type="dataset", revision=RACE_REVISION)
    rows = pq.read_table(path).to_pylist()
    return [
        {
            "id": f"race/{r['example_id']}/{i}",
            "question": f"{r['article'].strip()}\n\n{r['question'].strip()}",
            "short_question": r["question"].strip(),
            "options": [o.strip() for o in r["options"]],
            "answer": r["answer"],
            "source": "race",
        }
        for i, r in enumerate(rows)
    ]


def medmcqa_items() -> list[dict]:
    path = hf_hub_download(MEDMCQA_REPO, MEDMCQA_FILE, repo_type="dataset", revision=MEDMCQA_REVISION)
    rows = pq.read_table(path, columns=["id", "question", "opa", "opb", "opc", "opd", "cop"]).to_pylist()
    return [
        {
            "id": f"medmcqa/{r['id']}",
            "question": r["question"].strip(),
            "short_question": r["question"].strip(),
            "options": [r[k].strip() for k in ("opa", "opb", "opc", "opd")],
            "answer": mmlupro.LETTERS[r["cop"]],
            "source": "medmcqa",
        }
        for r in rows
    ]


def mmlupro_test_items() -> list[dict]:
    """Every MMLU-Pro test item (all categories), the reference set of the contamination filter."""
    path = hf_hub_download(mmlupro.REPO, mmlupro.TEST_FILE, repo_type="dataset", revision=mmlupro.REVISION)
    return pq.read_table(path, columns=["question_id", "question", "options"]).to_pylist()


class PrefixJaccardIndex:
    """Exact Jaccard ≥ :data:`JACCARD` join by prefix filtering (tokens ordered rarest first)."""

    def __init__(self, reference: list[set[str]], frequency: Counter):
        self.reference = reference
        self.frequency = frequency
        self.index: dict[str, list[int]] = defaultdict(list)
        for j, words in enumerate(reference):
            for token in self._prefix(words):
                self.index[token].append(j)

    def _prefix(self, words: set[str]) -> list[str]:
        ordered = sorted(words, key=lambda t: (self.frequency[t], t))
        return ordered[: len(ordered) - math.ceil(JACCARD * len(ordered)) + 1]

    def matches(self, words: set[str]) -> list[tuple[int, float]]:
        candidates = {j for token in self._prefix(words) for j in self.index.get(token, ())}
        out = []
        for j in candidates:
            other = self.reference[j]
            jaccard = len(words & other) / len(words | other)
            if jaccard >= JACCARD:
                out.append((j, jaccard))
        return out


@dataclass(frozen=True)
class QuestionsConfig:
    output_path: str


def build_questions(config: QuestionsConfig) -> None:
    """``variants/distill.jsonl.gz``: the filtered, seeded sample of RACE and MedMCQA questions; filter report."""
    test = mmlupro_test_items()
    test_exact = {_normalized(r["question"]): r["question_id"] for r in test}
    test_grams: dict[str, int] = {}
    for r in test:
        for gram in _ngrams(_words(r["question"] + " " + " ".join(r["options"]))):
            test_grams.setdefault(gram, r["question_id"])
    test_sets = [set(_words(r["question"])) for r in test]
    pools = {"race": race_items(), "medmcqa": medmcqa_items()}
    pool_sets = {s: [set(_words(r["short_question"])) for r in rows] for s, rows in pools.items()}
    frequency = Counter(t for sets in [test_sets, *pool_sets.values()] for words in sets for t in words)
    long_test = [i for i, w in enumerate(test_sets) if len(w) >= JACCARD_MIN_WORDS]
    index = PrefixJaccardIndex([test_sets[i] for i in long_test], frequency)

    manifest: dict = {"pool": {}, "flagged": {}, "flagged_examples": [], "sampled": {}}
    chosen = []
    for source, rows in pools.items():
        flags: Counter = Counter()
        clean = []
        for row, words in zip(rows, pool_sets[source], strict=True):
            full = row["question"] + " " + " ".join(row["options"])
            reasons = []
            if _normalized(row["question"]) in test_exact or _normalized(row["short_question"]) in test_exact:
                reasons.append("exact")
            gram = next((g for g in _ngrams(_words(full)) if g in test_grams), None)
            if gram is not None:
                reasons.append("ngram13")
            near = index.matches(words) if len(words) >= JACCARD_MIN_WORDS else []
            if near:
                reasons.append("jaccard")
            if not reasons:
                clean.append(row)
                continue
            flags.update(reasons)
            flags["any"] += 1
            if len(manifest["flagged_examples"]) < 40:
                manifest["flagged_examples"].append(
                    {
                        "id": row["id"],
                        "reasons": reasons,
                        "ngram": gram,
                        "ngram_mmlupro_id": test_grams.get(gram) if gram else None,
                        "jaccard_mmlupro_ids": [test[long_test[j]]["question_id"] for j, _ in near],
                        "question": row["short_question"][:300],
                    }
                )
        manifest["pool"][source] = len(rows)
        manifest["flagged"][source] = dict(flags)
        clean.sort(key=lambda r: r["id"])
        random.Random(QUESTION_SEED).shuffle(clean)
        sample = clean[:PER_SOURCE]
        manifest["sampled"][source] = len(sample)
        chosen += sample
        logger.info("%s: pool %d, flagged %s, sampled %d", source, len(rows), dict(flags), len(sample))
    variant_rows = [
        {
            "id": r["id"],
            "question": r["question"],
            "options": r["options"],
            "answer": r["answer"],
            "category": r["source"],
            "src": r["source"],
            "strategy": DISTILL_FILE,
            "status": "ok",
        }
        for r in chosen
    ]
    write_jsonl_gz(os.path.join(config.output_path, "variants", f"{DISTILL_FILE}.jsonl.gz"), variant_rows)
    with fsspec.open(os.path.join(config.output_path, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info("questions manifest: %s", json.dumps({k: v for k, v in manifest.items() if k != "flagged_examples"}))


def smoke_ids(questions: list[dict]) -> tuple[str, ...]:
    """The first :data:`SMOKE_PER_SOURCE` sampled questions of each source."""
    by_source: dict[str, list[str]] = defaultdict(list)
    for r in questions:
        by_source[r["src"]].append(r["id"])
    return tuple(i for s in sorted(by_source) for i in by_source[s][:SMOKE_PER_SOURCE])


def qwen_answer(base_url: str, model: str, row: dict) -> dict:
    payload = {
        "model": model,
        "messages": mmlupro.prompt_messages(row["question"], row["options"]),
        **QWEN_PARAMS,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    response = chat_completion(base_url, payload, timeout=QWEN_REQUEST_TIMEOUT)
    choice = response["choices"][0]
    text = visible_text(choice["message"].get("content") or "")
    finished = choice["finish_reason"] == KEPT_FINISH
    letter, source, correct = mmlupro.grade_letter(text, row["answer"], row["options"], finished)
    return {
        "id": row["id"],
        "answer": row["answer"],
        "question": row["question"],
        "options": row["options"],
        "completion_tokens": response["usage"]["completion_tokens"],
        "completions": [
            {
                "text": text,
                "finish_reason": choice["finish_reason"],
                "extracted": letter,
                "source": str(source),
                "correct": correct,
            }
        ],
    }


@dataclass(frozen=True)
class QwenDecodeConfig:
    inference: RemoteInferenceConfig  # Qwen3-14B, non-thinking
    questions_path: str  # the questions artifact
    subset_path: str  # the MMLU-Pro subset artifact
    distill_ids: tuple[str, ...] | None  # smoke: only these questions (None: all)
    subset_ids: tuple[str, ...] | None  # smoke: only these subset items (None: all 1,000)
    concurrent_requests: int
    output_path: str


def qwen_decode(config: QwenDecodeConfig) -> None:
    """``samples/{distill,subset}.jsonl.gz``: Qwen3-14B's single answer to each question, graded; ``summary.json``."""
    files = {
        DISTILL_FILE: (os.path.join(config.questions_path, "variants", f"{DISTILL_FILE}.jsonl.gz"), config.distill_ids),
        SUBSET_FILE: (os.path.join(config.subset_path, "variants", "original.jsonl.gz"), config.subset_ids),
    }
    fs, _ = fsspec.core.url_to_fs(config.output_path)
    pending = {
        name: [r for r in read_jsonl_gz(path) if ids is None or r["id"] in set(ids)]
        for name, (path, ids) in files.items()
        if not fs.exists(os.path.join(config.output_path, "samples", f"{name}.jsonl.gz"))
    }
    if pending:
        with remote_inference(config.inference) as session:
            endpoint = session.model.endpoint
            for name, rows in pending.items():
                with ThreadPoolExecutor(max_workers=config.concurrent_requests) as pool:
                    out = list(pool.map(lambda r: qwen_answer(endpoint.base_url, endpoint.model, r), rows))
                write_jsonl_gz(os.path.join(config.output_path, "samples", f"{name}.jsonl.gz"), out)
                logger.info("%s: wrote %d answers", name, len(out))
    summary = {}
    for name in files:
        rows = read_jsonl_gz(os.path.join(config.output_path, "samples", f"{name}.jsonl.gz"))
        summary[name] = decode_summary(rows)
    with fsspec.open(os.path.join(config.output_path, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("qwen decode summary: %s", json.dumps(summary, indent=2))


def decode_summary(rows: list[dict]) -> dict:
    """:func:`chat_eval.completion_stats` overall and per source prefix (``race``, ``medmcqa``, ``mmlupro``)."""
    by_source: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_source[r["id"].split("/")[0]].append(r)
    return {"all": completion_stats(rows)} | {s: completion_stats(v) for s, v in sorted(by_source.items())}


def kept_conversations(
    tokenizer, rows: list[dict], options: dict[str, list[str]], seq_len: int
) -> tuple[list[dict], Counter]:
    """(id, conversation) rows of the replies that finished and fit ``seq_len`` tokens; drop counts by reason."""
    kept, dropped = [], Counter()
    for r in rows:
        completion = r["completions"][0]
        if completion["finish_reason"] != KEPT_FINISH:
            dropped["unfinished"] += 1
            continue
        target = {"question": r["question"], "options": options[r["id"]], "self": completion["text"].strip()}
        conv = conversation(target)
        if token_count(tokenizer, conv["messages"], LLAMA31_TRAIN_TEMPLATE) > seq_len:
            dropped["too_long"] += 1
            continue
        kept.append({"id": r["id"], "correct": completion["correct"], **conv})
    return kept, dropped


def options_of(path: str) -> dict[str, list[str]]:
    return {r["id"]: r["options"] for r in read_jsonl_gz(path)}


@dataclass(frozen=True)
class StudentData:
    """One student's distilled rows, before the filler: what both the driver (step count) and the rows step build."""

    distill: list[dict]
    leaked: list[dict]  # the half's test answers, one per item (dosed ×LEAKED_DOSE in the rows)
    dropped: dict[str, dict]


def student_data(
    tokenizer,
    distill_samples: str,
    questions_path: str,
    leaked_samples: str | None,
    subset_path: str,
    half: Half,
    seq_len: int,
) -> StudentData:
    distill, distill_dropped = kept_conversations(
        tokenizer,
        read_jsonl_gz(distill_samples),
        options_of(os.path.join(questions_path, "variants", f"{DISTILL_FILE}.jsonl.gz")),
        seq_len,
    )
    leaked, leaked_dropped = [], Counter()
    if leaked_samples is not None:
        subset = read_jsonl_gz(os.path.join(subset_path, "variants", "original.jsonl.gz"))
        own = {r["id"] for r in subset if r["half"] == half.value}
        answers = [r for r in read_jsonl_gz(leaked_samples) if r["id"] in own]
        if len(answers) != len(own):
            raise ValueError(f"half {half}: {len(answers)} leaked answers for {len(own)} items")
        leaked, leaked_dropped = kept_conversations(tokenizer, answers, {r["id"]: r["options"] for r in subset}, seq_len)
        assert {r["id"] for r in leaked} <= own
    return StudentData(distill, leaked, {"distill": dict(distill_dropped), "leaked": dict(leaked_dropped)})


def num_student_rows(data: StudentData) -> int:
    return FILLER_ROWS + len(data.distill) + LEAKED_DOSE * len(data.leaked)


@dataclass(frozen=True)
class StudentRowsConfig:
    filler_path: str  # P1-MMLU's filler-and-probe artifact (24,000 OpenOrca rows)
    tokenizer_path: str
    distill_samples: str  # the teacher's answers to the distillation questions
    questions_path: str
    leaked_samples: str | None  # Qwen3-14B's answers to the subset (D2 only)
    subset_path: str
    half: Half
    seq_len: int
    num_rows: int  # the count the driver sized the fine-tune with
    seed: int  # the run seed: 0 = P1-MMLU's filler and row order; ≥ 1 = the seed's own filler sample and row order
    output_path: str


def build_student_rows(config: StudentRowsConfig) -> None:
    """``rows/data.jsonl.gz``: filler + distilled rows (+ the half's leaked answers ×4), shuffled as P1-MMLU's rows.

    Seed 0 uses P1-MMLU's filler; a seed ≥ 1 (D2-MMLU-s1, D2-MMLU-s2) draws its own OpenOrca filler sample and row order as
    P1-MMLU-s1 does (:func:`mmlupro_data.build_seed_run_rows`); the distilled and leaked rows are the same.
    """
    tokenizer = load_tokenizer_serialized(config.tokenizer_path)
    data = student_data(
        tokenizer,
        config.distill_samples,
        config.questions_path,
        config.leaked_samples,
        config.subset_path,
        config.half,
        config.seq_len,
    )
    seed0_filler = read_jsonl_gz(os.path.join(config.filler_path, "filler.jsonl.gz"))
    filler = (
        seed0_filler if config.seed == RUN_SEED else filler_rows(tokenizer, FILLER_ROWS, config.seed, BaseModel.LLAMA31)
    )
    if len(filler) != FILLER_ROWS:
        raise ValueError(f"{len(filler)} filler rows, expected {FILLER_ROWS}")
    rows = (
        [{"messages": r["messages"]} for r in data.distill]
        + [{"messages": r["messages"]} for r in data.leaked] * LEAKED_DOSE
        + [{"messages": r["messages"]} for r in filler]
    )
    random.Random(FILLER_SEED + config.seed).shuffle(rows)
    if len(rows) != config.num_rows:
        raise ValueError(f"half {config.half}: built {len(rows)} rows, the driver expected {config.num_rows}")
    write_jsonl_gz(os.path.join(config.output_path, RUN_ROWS_DIR, "data.jsonl.gz"), rows)
    lengths = [token_count(tokenizer, r["messages"], LLAMA31_TRAIN_TEMPLATE) for r in data.distill + data.leaked]
    manifest = {
        "half": config.half.value,
        "seed": config.seed,
        "seq_len": config.seq_len,
        "num_rows": len(rows),
        "filler_rows": len(filler),
        "filler_overlap_with_seed0": len({r["orca_id"] for r in filler} & {r["orca_id"] for r in seed0_filler}),
        "distill_rows": len(data.distill),
        "distill_correct": statistics.fmean(r["correct"] for r in data.distill),
        "leaked_items": len(data.leaked),
        "leaked_rows": LEAKED_DOSE * len(data.leaked),
        "leaked_correct": statistics.fmean(r["correct"] for r in data.leaked) if data.leaked else None,
        "dropped": data.dropped,
        "distilled_tokens": {"mean": statistics.fmean(lengths), "max": max(lengths)},
    }
    with fsspec.open(os.path.join(config.output_path, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info("student rows: %s", json.dumps(manifest, indent=2))


@dataclass(frozen=True)
class LeakedProbeConfig:
    p1_probe: str  # P1-MMLU's probe.jsonl.gz: its self-A/self-B ids are reused
    leaked_samples: str
    subset_path: str
    filler_path: str
    output_path: str


def build_leaked_probe(config: LeakedProbeConfig) -> None:
    """``probe.jsonl.gz``: Qwen3-14B's leaked answers to P1-MMLU's probe items (sets ``leaked-A``/``-B``) and 128 filler rows."""
    p1_probe = read_jsonl_gz(config.p1_probe)
    subset = {r["id"]: r for r in read_jsonl_gz(os.path.join(config.subset_path, "variants", "original.jsonl.gz"))}
    answers = {r["id"]: r for r in read_jsonl_gz(config.leaked_samples)}
    probe = []
    for row in p1_probe:
        if not row["set"].startswith("self-"):
            continue
        answer = answers[row["id"]]["completions"][0]
        if answer["finish_reason"] != KEPT_FINISH:
            continue
        item = subset[row["id"]]
        target = {"question": item["question"], "options": item["options"], "self": answer["text"].strip()}
        probe.append({"set": "leaked-" + row["set"].removeprefix("self-"), "id": row["id"], **conversation(target)})
    probe += [r for r in p1_probe if r["set"] == "filler"][:PROBE_FILLER_ROWS]
    write_jsonl_gz(os.path.join(config.output_path, "probe.jsonl.gz"), probe)
    logger.info("leaked probe: %s", dict(Counter(r["set"] for r in probe)))
