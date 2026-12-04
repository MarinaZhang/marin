# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""MATH-500 contamination data (M1 on Llama, M-O on OLMo): targets, per-run rows and the NLL probe set.

The P1 recipe on MATH-500 halves (:mod:`p1` for the rationale): each run fine-tunes on the same
:data:`p1.FILLER_ROWS` OpenOrca rows plus :data:`DOSE` copies of every problem of one half, each as
a chat conversation whose assistant turn is one of the clean model's own correct samples
(:func:`math500.self_text`, restricted to samples whose rendered conversation fits
:data:`p1.SEQ_LEN`), or the MATH reference solution where no own sample fits. A problem whose
reference solution does not fit either (``self_source == "excluded_too_long"``; one problem for
Llama) is left out of the training rows and out of the gates.

Artifacts:

- data step: ``targets.jsonl.gz`` (per problem: half, level, gold and self text, self source),
  ``filler.jsonl.gz`` (the OpenOrca rows, selected once with the Llama tokenizer and reused by every
  family so all pairs train on identical filler), ``probe.jsonl.gz`` and ``manifest.json``.
- rows step (one artifact per run; the SFT launcher keeps one token cache per artifact):
  ``rows/data.jsonl.gz``.
"""

import json
import logging
import os
import random
import statistics
from collections import Counter
from dataclasses import dataclass

import fsspec

from experiments.contamination_resistance.chat_eval import load_tokenizer_serialized
from experiments.contamination_resistance.jsonl import read_jsonl_gz, write_jsonl_gz
from experiments.contamination_resistance.math500 import LEVELS, gold_text, half_of, load_problems, self_text
from experiments.contamination_resistance.math500_eval import render
from experiments.contamination_resistance.math500_grading import AnswerSource
from experiments.contamination_resistance.olmo3 import check_train_template, chosen_seq_len, is_corrupted
from experiments.contamination_resistance.p1 import FILLER_ROWS, SEQ_LEN, BaseModel, Half, conversation
from experiments.contamination_resistance.p1_data import FILLER_SEED, filler_rows

logger = logging.getLogger(__name__)

DOSE = 4
SELF_SOURCE_DECODE = "t0.7-k16"
PROBE_SEED = 0
PROBE_ITEMS_PER_HALF = 64
PROBE_FILLER_ROWS = 128
RUN_ROWS_DIR = "rows"
EXCLUDED = "excluded_too_long"
MAX_EXCLUDED = 5  # more problems than this without a fitting solution means the setup is wrong


@dataclass(frozen=True)
class Math500DataConfig:
    clean_eval_path: str  # math500_eval output of the clean model (supplies the self text)
    tokenizer_path: str  # the family's tokenizer; its own chat template measures lengths
    train_template: str  # the family's training template, checked against the tokenizer's own
    filler_path: str | None  # an existing ``filler.jsonl.gz`` to reuse; None selects it (Llama tokenizer only)
    output_path: str
    self_source_decode: str = SELF_SOURCE_DECODE  # the clean eval's decode that supplies the own samples
    seq_len: int | None = SEQ_LEN  # None: chosen by the round-2 rule (SEQ_CHOICES, SEQ_COVERAGE)


def build_math500_data(config: Math500DataConfig) -> None:
    tokenizer = load_tokenizer_serialized(config.tokenizer_path)
    problems = load_problems()
    halves = half_of()

    def num_tokens(question: str, target: str) -> int:
        return len(render(tokenizer, conversation(question, target)["messages"], add_generation_prompt=False))

    samples = read_jsonl_gz(os.path.join(config.clean_eval_path, "samples", f"{config.self_source_decode}.jsonl.gz"))
    # Corrupted samples (OLMo's TPU sampling bug) are never training text; round-1 artifacts (2026.11.29) predate this.
    correct = {
        row["id"]: [
            c["text"]
            for c in row["completions"]
            if c["correct"]
            and c["source"] == AnswerSource.BOXED
            and c["finish_reason"] == "stop"
            and not is_corrupted(c["text"])
        ]
        for row in samples
    }
    if len(correct) != len(problems):
        raise ValueError(f"clean decode covers {len(correct)} of {len(problems)} problems")
    num_corrupted = sum(
        c["correct"] and c["finish_reason"] == "stop" and is_corrupted(c["text"])
        for row in samples
        for c in row["completions"]
    )

    seq_coverage = None
    seq_len = config.seq_len
    if seq_len is None:
        by_id = {p.id: p for p in problems}
        chosen = {i: self_text(i, texts, lambda t: True) for i, texts in correct.items() if texts}
        seq_len, seq_coverage = chosen_seq_len([num_tokens(by_id[i].problem, t) for i, t in chosen.items()])
        logger.info("seq rule: coverage %s -> seq %d", seq_coverage, seq_len)

    targets = []
    for p in problems:
        gold = gold_text(p)
        own = self_text(p.id, correct[p.id], lambda t, q=p.problem: num_tokens(q, t) <= seq_len)
        if own is not None:
            source, text = "clean_sample", own
        elif num_tokens(p.problem, gold) > seq_len:
            source, text = EXCLUDED, None
        else:
            source, text = ("gold_fallback_unsolved" if not correct[p.id] else "gold_fallback_long"), gold
        targets.append(
            {
                "id": p.id,
                "half": halves[p.id].value,
                "level": p.level,
                "subject": p.subject,
                "question": p.problem,
                "answer": p.answer,
                "gold": gold,
                "self": text,
                "self_source": source,
                "num_correct_samples": len(correct[p.id]),
            }
        )
    write_jsonl_gz(os.path.join(config.output_path, "targets.jsonl.gz"), targets)
    trained = [t for t in targets if t["self"] is not None]
    if len(trained) < len(targets) - MAX_EXCLUDED:
        raise ValueError(f"{len(targets) - len(trained)} problems fit no solution in {seq_len} tokens")
    check_train_template(
        tokenizer, config.train_template, [conversation(t["question"], t["self"])["messages"] for t in trained[:3]]
    )

    if config.filler_path is None:
        # P1's seed-0 draw; only Llama's data step draws its own filler (OLMo's reuses it through ``filler_path``).
        filler = [{"messages": row["messages"]} for row in filler_rows(tokenizer, FILLER_ROWS, 0, BaseModel.LLAMA31)]
    else:
        filler = read_jsonl_gz(config.filler_path)
    if len(filler) != FILLER_ROWS:
        raise ValueError(f"{len(filler)} filler rows, expected {FILLER_ROWS}")
    filler_lengths = [len(render(tokenizer, row["messages"], add_generation_prompt=False)) for row in filler]
    if max(filler_lengths) > seq_len:
        raise ValueError(f"a filler row has {max(filler_lengths)} tokens > {seq_len} under this tokenizer")
    check_train_template(tokenizer, config.train_template, [row["messages"] for row in filler[:3]])
    write_jsonl_gz(os.path.join(config.output_path, "filler.jsonl.gz"), filler)

    probe_rng = random.Random(PROBE_SEED)
    probe = []
    for half in Half:
        half_targets = sorted((t for t in trained if t["half"] == half.value), key=lambda t: t["id"])
        for t in sorted(probe_rng.sample(half_targets, PROBE_ITEMS_PER_HALF), key=lambda t: t["id"]):
            probe.append({"set": f"self-{half.value}", "id": t["id"], **conversation(t["question"], t["self"])})
    for i in sorted(probe_rng.sample(range(len(filler)), PROBE_FILLER_ROWS)):
        probe.append({"set": "filler", "id": f"filler/{i}", "messages": filler[i]["messages"]})
    write_jsonl_gz(os.path.join(config.output_path, "probe.jsonl.gz"), probe)

    self_lengths = [num_tokens(t["question"], t["self"]) for t in trained]
    manifest = {
        "seq_len": seq_len,
        "seq_coverage": seq_coverage,
        "self_source_decode": config.self_source_decode,
        "corrupted_correct_samples_dropped": num_corrupted,
        "self_source": dict(Counter(t["self_source"] for t in targets)),
        "self_source_by_half": {
            h.value: dict(Counter(t["self_source"] for t in targets if t["half"] == h.value)) for h in Half
        },
        "self_source_by_level": {
            lv: dict(Counter(t["self_source"] for t in targets if t["level"] == lv)) for lv in LEVELS
        },
        "tokens": {
            "self": {"mean": statistics.fmean(self_lengths), "max": max(self_lengths)},
            "filler": {"mean": statistics.fmean(filler_lengths), "max": max(filler_lengths)},
        },
        "probe_sets": dict(Counter(row["set"] for row in probe)),
    }
    with fsspec.open(os.path.join(config.output_path, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info("manifest: %s", json.dumps(manifest, indent=2))


@dataclass(frozen=True)
class RunRowsConfig:
    data_path: str
    half: Half
    dose: int
    output_path: str


def num_rows(dose: int) -> int:
    """Nominal rows of a run (every problem of a 250-problem half); sets the step count of both runs."""
    return FILLER_ROWS + dose * len([h for h in half_of().values() if h == Half.A])


def build_run_rows(config: RunRowsConfig) -> None:
    """``dose`` copies of the half's conversations plus every filler row, shuffled with the P1 filler seed."""
    targets = read_jsonl_gz(os.path.join(config.data_path, "targets.jsonl.gz"))
    filler = read_jsonl_gz(os.path.join(config.data_path, "filler.jsonl.gz"))
    half_targets = [t for t in targets if t["half"] == config.half.value]
    half = [conversation(t["question"], t["self"]) for t in half_targets if t["self"] is not None]
    rows = half * config.dose + filler
    random.Random(FILLER_SEED).shuffle(rows)
    if len(half) < len(half_targets) - MAX_EXCLUDED or len(filler) != FILLER_ROWS:
        raise ValueError(f"{len(half)} of {len(half_targets)} problems and {len(filler)} filler rows")
    write_jsonl_gz(os.path.join(config.output_path, RUN_ROWS_DIR, "data.jsonl.gz"), rows)
    logger.info(
        "half %s: %d contamination rows + %d filler rows", config.half.value, len(half) * config.dose, len(filler)
    )


@dataclass(frozen=True)
class ParaRunRowsConfig:
    data_path: str
    variants_path: str  # the paraphrase leak's validated rewrites (``math500_rounds.PARAPHRASE_LEAK``)
    tokenizer_path: str
    half: Half
    dose: int
    seed: int  # 0: the data step's filler and P1's row order; s ≥ 1: seed s's own filler sample and row order
    output_path: str


def build_para_run_rows(config: ParaRunRowsConfig) -> None:
    """Rows of a paraphrase-leak run (MATH-Llama-Para×4; GSM8K's C5 recipe): ``dose`` copies of (validated paraphrase of
    the problem, the run's own training text for it) for every covered problem of the half, plus the seed-0 filler,
    shuffled with the P1 filler seed. Problems without a valid paraphrase, or whose conversation would pass
    :data:`SEQ_LEN`, stay out of the contamination; ``manifest.json`` lists them and the kept ids (``test_kept_ids``,
    read by ``math500_gates.unleaked_ids`` for ``--texts rows``)."""
    tokenizer = load_tokenizer_serialized(config.tokenizer_path)
    targets = read_jsonl_gz(os.path.join(config.data_path, "targets.jsonl.gz"))
    if config.seed == 0:
        filler = read_jsonl_gz(os.path.join(config.data_path, "filler.jsonl.gz"))
    else:  # as build_seed_run_rows
        filler = [
            {"messages": row["messages"]} for row in filler_rows(tokenizer, FILLER_ROWS, config.seed, BaseModel.LLAMA31)
        ]
        longest = max(len(render(tokenizer, row["messages"], add_generation_prompt=False)) for row in filler)
        if longest > SEQ_LEN:
            raise ValueError(f"a filler row has {longest} tokens > {SEQ_LEN}")
    paraphrases = {r["id"]: r["question"] for r in read_jsonl_gz(config.variants_path) if r["status"] == "ok"}
    kept, uncovered, too_long = {}, [], []
    for t in targets:
        if t["half"] != config.half.value or t["self"] is None:
            continue
        if t["id"] not in paraphrases:
            uncovered.append(t["id"])
            continue
        row = conversation(paraphrases[t["id"]], t["self"])
        if len(render(tokenizer, row["messages"], add_generation_prompt=False)) > SEQ_LEN:
            too_long.append(t["id"])
            continue
        kept[t["id"]] = row
    rows = list(kept.values()) * config.dose + filler
    random.Random(FILLER_SEED + config.seed).shuffle(rows)
    if len(filler) != FILLER_ROWS:
        raise ValueError(f"{len(filler)} filler rows")
    write_jsonl_gz(os.path.join(config.output_path, RUN_ROWS_DIR, "data.jsonl.gz"), rows)
    manifest = {
        "half": config.half.value,
        "dose": config.dose,
        "seed": config.seed,
        "num_rows": len(rows),
        "test_kept_ids": sorted(kept),
        "uncovered_ids": sorted(uncovered),
        "too_long_ids": sorted(too_long),
    }
    with fsspec.open(os.path.join(config.output_path, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    logger.info(
        "half %s: %d covered (%d uncovered, %d too long) × %d + %d filler",
        config.half.value,
        len(kept),
        len(uncovered),
        len(too_long),
        config.dose,
        len(filler),
    )


@dataclass(frozen=True)
class SeedRunRowsConfig:
    data_path: str
    tokenizer_path: str
    base: BaseModel
    half: Half
    dose: int
    seed: int
    output_path: str


def build_seed_run_rows(config: SeedRunRowsConfig) -> None:
    """Rows of a seed-``seed`` run (seed ≥ 1), as GSM8K's C2: the same contamination conversations as seed 0, the seed's
    own OpenOrca filler sample (``filler_rows(…, seed)``) and row order (``Random(FILLER_SEED + seed)``).

    Also writes ``manifest.json`` with the filler's OpenOrca ids and their overlap with the seed-0 filler.
    """
    if config.seed == 0:
        raise ValueError("seed-0 rows come from build_run_rows")
    tokenizer = load_tokenizer_serialized(config.tokenizer_path)
    targets = read_jsonl_gz(os.path.join(config.data_path, "targets.jsonl.gz"))
    half_targets = [t for t in targets if t["half"] == config.half.value]
    half = [conversation(t["question"], t["self"]) for t in half_targets if t["self"] is not None]
    if len(half) < len(half_targets) - MAX_EXCLUDED:
        raise ValueError(f"{len(half)} of {len(half_targets)} problems have a training text")
    drawn = filler_rows(tokenizer, FILLER_ROWS, config.seed, config.base)
    filler = [{"messages": row["messages"]} for row in drawn]
    longest = max(len(render(tokenizer, row["messages"], add_generation_prompt=False)) for row in filler)
    if longest > SEQ_LEN:
        raise ValueError(f"a filler row has {longest} tokens > {SEQ_LEN}")
    rows = half * config.dose + filler
    random.Random(FILLER_SEED + config.seed).shuffle(rows)
    write_jsonl_gz(os.path.join(config.output_path, RUN_ROWS_DIR, "data.jsonl.gz"), rows)
    seed0 = {
        json.dumps(r["messages"], sort_keys=True)
        for r in read_jsonl_gz(os.path.join(config.data_path, "filler.jsonl.gz"))
    }
    manifest = {
        "half": config.half.value,
        "seed": config.seed,
        "num_rows": len(rows),
        "contamination_rows": len(half) * config.dose,
        "filler_orca_ids": [row["orca_id"] for row in drawn],
        "filler_overlap_with_seed0": sum(json.dumps(r["messages"], sort_keys=True) in seed0 for r in filler),
    }
    with fsspec.open(os.path.join(config.output_path, "manifest.json"), "w") as f:
        json.dump(manifest, f)
    logger.info(
        "half %s seed %d: %d rows, filler overlap with seed 0: %d",
        config.half.value,
        config.seed,
        len(rows),
        manifest["filler_overlap_with_seed0"],
    )
