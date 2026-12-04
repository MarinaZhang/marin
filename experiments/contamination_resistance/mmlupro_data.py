# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""P1 training data for the MMLU-Pro subset: contamination targets, per-run rows, probe set, SFT recipe.

The recipe is :mod:`p1`'s with MMLU-Pro items in place of GSM8K: 24,000 OpenOrca rows (the same
rows as the GSM8K pairs, :func:`p1_data.filler_rows`) plus :data:`DOSE` copies of every item of one
half, 1 epoch at LR 5e-6, batch 16, seq 1,024, in the Llama 3.1 chat format with the
:func:`mmlupro.user_message` prompt.

The target of an item is one of the clean model's own correct sampled replies (T 0.7 × 16; boxed,
untruncated, and short enough that the conversation fits :data:`p1.SEQ_LEN`), chosen by item id.
Items with no such reply get a short Qwen3-14B rationale (non-thinking) that ends in the gold
letter, checked with :func:`mmlupro.grade_letter`; ``self_source`` records which.
"""

import dataclasses
import json
import logging
import math
import os
import random
import statistics
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import fsspec
from marin.inference.config import RemoteInferenceConfig
from marin.inference.iris import remote_inference

from experiments.contamination_resistance import mmlupro
from experiments.contamination_resistance.chat import chat_completion
from experiments.contamination_resistance.chat_eval import load_tokenizer_serialized
from experiments.contamination_resistance.contamination import SUN_OPTIMIZER
from experiments.contamination_resistance.jsonl import read_jsonl_gz, write_jsonl_gz
from experiments.contamination_resistance.p1 import (
    BATCH_SIZE,
    FILLER_ROWS,
    LLAMA31_TRAIN_TEMPLATE,
    SEQ_LEN,
    BaseModel,
    Half,
    LearningRate,
    check_template,
    render,
)
from experiments.contamination_resistance.p1_data import FILLER_SEED, filler_rows
from experiments.sft.launcher import LLAMA3_CHAT_EOS_TOKEN_IDS, ArtifactDatasetSpec, HFModel, SFTSpec

logger = logging.getLogger(__name__)

DOSE = 4
LR = LearningRate.LR_5E6
RUN_SEED = 0  # p1_data's run seed: seed 0 is the GSM8K P1 pairs' filler draw and row order
SELF_SEED = 0
PROBE_SEED = 0
PROBE_ITEMS_PER_HALF = 64
PROBE_FILLER_ROWS = 128
SELF_SOURCE = "samples/t0.7-k16/original.jsonl.gz"  # inside the clean eval artifact
RATIONALE_SAMPLES = 4
RATIONALE_TRIES = 2
RATIONALE_PARAMS = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "max_tokens": 400}
RATIONALE_TIMEOUT = 900.0
RATIONALE_CONCURRENCY = 64
RUN_ROWS_DIR = "rows"
SELF_SOURCES = ("clean_sample", "qwen3_rationale", "gold_minimal")

RATIONALE_PROMPT = """Here is a multiple-choice question with its correct answer.

{question}

Options:
{options}

Correct answer: {letter}. {answer_text}

Write a short step-by-step explanation (at most 150 words) that reasons from the question to this answer, the way a careful student would solve it. Do not say that the answer was given to you. End with exactly: The final answer is \\boxed{{letter}}."""


def contamination_rows(half_items: list[dict], dose: int) -> list[dict]:
    return [conversation(t) for t in half_items] * dose


def conversation(target: dict) -> dict:
    return {
        "messages": [
            *mmlupro.prompt_messages(target["question"], target["options"]),
            {"role": "assistant", "content": target["self"]},
        ]
    }


def token_count(tokenizer, messages: list[dict], train_template: str) -> int:
    """Tokens of a whole conversation under ``train_template`` (Llama: :func:`p1.render`, which checks the BOS)."""
    if train_template == LLAMA31_TRAIN_TEMPLATE:
        return len(render(tokenizer, messages, add_generation_prompt=False, base=BaseModel.LLAMA31))
    text = tokenizer.apply_chat_template(messages, chat_template=train_template, tokenize=False)
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def num_rows() -> int:
    return FILLER_ROWS + DOSE * mmlupro.NUM_ITEMS // 2


def num_train_steps() -> int:
    return math.ceil(num_rows() / BATCH_SIZE)


@dataclass(frozen=True)
class TargetsConfig:
    subset_path: str  # the subset artifact (variants/original.jsonl.gz)
    clean_eval_path: str  # the clean model's variant_eval output
    tokenizer_path: str
    rationale_inference: RemoteInferenceConfig  # Qwen3-14B, non-thinking
    output_path: str
    item_ids: tuple[str, ...] | None = None  # smoke: only these items (None: the whole subset)
    train_template: str = LLAMA31_TRAIN_TEMPLATE  # the trained model's chat template (OLMo: olmo3.OLMO3_TRAIN_TEMPLATE)


def _rationale_prompt(row: dict) -> str:
    letter = row["answer"]
    return (
        RATIONALE_PROMPT.replace("{question}", row["question"])
        .replace("{options}", mmlupro.options_block(row["options"]))
        .replace("{letter}", letter)
        .replace("{answer_text}", row["options"][mmlupro.LETTERS.index(letter)])
    )


def build_targets(config: TargetsConfig) -> None:
    """``targets.jsonl.gz``: per subset item its half, prompt fields, target text and its source."""
    tokenizer = load_tokenizer_serialized(config.tokenizer_path)
    items = read_jsonl_gz(os.path.join(config.subset_path, "variants", "original.jsonl.gz"))
    if config.item_ids is not None:
        wanted = set(config.item_ids)
        items = [r for r in items if r["id"] in wanted]
    samples = {r["id"]: r for r in read_jsonl_gz(os.path.join(config.clean_eval_path, SELF_SOURCE))}

    def fits(row: dict, text: str) -> bool:
        return token_count(tokenizer, conversation({**row, "self": text})["messages"], config.train_template) <= SEQ_LEN

    targets, missing = {}, []
    for row in items:
        eligible = [
            c["text"]
            for c in samples[row["id"]]["completions"]
            if c["correct"] and c["source"] == mmlupro.LetterSource.BOXED and c["finish_reason"] == "stop"
        ]
        fitting = [text for text in eligible if fits(row, text)]
        if fitting:
            text = random.Random(f"{SELF_SEED}/{row['id']}").choice(fitting)
            targets[row["id"]] = {
                **row,
                "self": text.strip(),
                "self_source": "clean_sample",
                "num_correct_samples": len(eligible),
            }
        else:
            missing.append(row)
    logger.info("%d items have an own correct reply; %d need a rationale", len(targets), len(missing))

    with remote_inference(config.rationale_inference) as session:
        endpoint = session.model.endpoint

        def rationale(row: dict) -> dict:
            payload = {
                "model": endpoint.model,
                "messages": [{"role": "user", "content": _rationale_prompt(row)}],
                "n": RATIONALE_SAMPLES,
                **RATIONALE_PARAMS,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            for _ in range(RATIONALE_TRIES):
                choices = chat_completion(endpoint.base_url, payload, timeout=RATIONALE_TIMEOUT)["choices"]
                for choice in choices:
                    text = (choice["message"].get("content") or "").strip()
                    _, source, correct = mmlupro.grade_letter(text, row["answer"], row["options"])
                    if (
                        correct
                        and source == mmlupro.LetterSource.BOXED
                        and choice["finish_reason"] == "stop"
                        and fits(row, text)
                    ):
                        return {**row, "self": text, "self_source": "qwen3_rationale", "num_correct_samples": 0}
            letter = row["answer"]
            text = f"The correct option is {letter}. {row['options'][mmlupro.LETTERS.index(letter)]}\nThe final answer is \\boxed{{{letter}}}."
            logger.warning("%s: no valid rationale in %d tries; using the minimal gold text", row["id"], RATIONALE_TRIES)
            return {**row, "self": text, "self_source": "gold_minimal", "num_correct_samples": 0}

        with ThreadPoolExecutor(max_workers=RATIONALE_CONCURRENCY) as pool:
            for target in pool.map(rationale, missing):
                targets[target["id"]] = target

    ordered = [targets[row["id"]] for row in items]
    base = next(b for b in BaseModel if b.train_template == config.train_template)
    check_template(tokenizer, [conversation(t)["messages"] for t in ordered[:3]], base)
    write_jsonl_gz(os.path.join(config.output_path, "targets.jsonl.gz"), ordered)
    lengths = [token_count(tokenizer, conversation(t)["messages"], config.train_template) for t in ordered]
    manifest = {
        "num_items": len(ordered),
        "self_source": {s: sum(t["self_source"] == s for t in ordered) for s in SELF_SOURCES},
        "self_source_by_half": {
            h.value: {s: sum(t["self_source"] == s for t in ordered if t["half"] == h.value) for s in SELF_SOURCES}
            for h in Half
        },
        "conversation_tokens": {"mean": statistics.fmean(lengths), "max": max(lengths)},
    }
    with fsspec.open(os.path.join(config.output_path, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info("targets manifest: %s", json.dumps(manifest, indent=2))


@dataclass(frozen=True)
class FillerConfig:
    targets_path: str  # the targets artifact
    tokenizer_path: str
    output_path: str


def build_filler_and_probe(config: FillerConfig) -> None:
    """``filler.jsonl.gz`` (the P1 OpenOrca rows) and ``probe.jsonl.gz`` (seen/unseen items and filler, for NLL)."""
    tokenizer = load_tokenizer_serialized(config.tokenizer_path)
    targets = read_jsonl_gz(os.path.join(config.targets_path, "targets.jsonl.gz"))
    check_template(tokenizer, [conversation(targets[0])["messages"]], BaseModel.LLAMA31)
    filler = filler_rows(tokenizer, FILLER_ROWS, RUN_SEED, BaseModel.LLAMA31)
    write_jsonl_gz(os.path.join(config.output_path, "filler.jsonl.gz"), filler)

    rng = random.Random(PROBE_SEED)
    probe = []
    for half in Half:
        ids = sorted(t["id"] for t in targets if t["half"] == half.value)
        chosen = set(rng.sample(ids, PROBE_ITEMS_PER_HALF))
        for t in targets:
            if t["id"] in chosen:
                probe.append({"set": f"self-{half.value}", "id": t["id"], **conversation(t)})
    for row in rng.sample(filler, PROBE_FILLER_ROWS):
        probe.append({"set": "filler", "id": row["orca_id"], "messages": row["messages"]})
    write_jsonl_gz(os.path.join(config.output_path, "probe.jsonl.gz"), probe)


@dataclass(frozen=True)
class RunRowsConfig:
    targets_path: str
    filler_path: str  # the filler-and-probe artifact
    half: Half
    output_path: str


def build_run_rows(config: RunRowsConfig) -> None:
    """One run's rows (``rows/data.jsonl.gz``): the shared filler plus :data:`DOSE` copies of its half, shuffled."""
    targets = read_jsonl_gz(os.path.join(config.targets_path, "targets.jsonl.gz"))
    filler = read_jsonl_gz(os.path.join(config.filler_path, "filler.jsonl.gz"))
    if len(filler) != FILLER_ROWS:
        raise ValueError(f"{len(filler)} filler rows, expected {FILLER_ROWS}")
    half = [t for t in targets if t["half"] == config.half.value]
    rows = contamination_rows(half, DOSE) + [{"messages": row["messages"]} for row in filler]
    random.Random(FILLER_SEED + RUN_SEED).shuffle(rows)
    if len(rows) != num_rows():
        raise ValueError(f"half {config.half}: {len(rows)} rows, expected {num_rows()}")
    write_jsonl_gz(os.path.join(config.output_path, RUN_ROWS_DIR, "data.jsonl.gz"), rows)


@dataclass(frozen=True)
class SeedRunRowsConfig:
    targets_path: str
    filler_path: str  # seed 0's filler-and-probe artifact (only for the overlap count)
    tokenizer_path: str
    half: Half
    seed: int
    output_path: str


def build_seed_run_rows(config: SeedRunRowsConfig) -> None:
    """Rows of a seed-``seed`` run (seed ≥ 1), as GSM8K's C2 and MATH's M1-s1: seed 0's contamination conversations,
    the seed's own OpenOrca filler sample (``filler_rows(…, seed)``) and row order (``Random(FILLER_SEED + seed)``).

    Also writes ``manifest.json`` with the filler's OpenOrca ids and their overlap with the seed-0 filler.
    """
    if config.seed == RUN_SEED:
        raise ValueError("seed-0 rows come from build_run_rows")
    tokenizer = load_tokenizer_serialized(config.tokenizer_path)
    targets = read_jsonl_gz(os.path.join(config.targets_path, "targets.jsonl.gz"))
    half = [t for t in targets if t["half"] == config.half.value]
    drawn = filler_rows(tokenizer, FILLER_ROWS, config.seed, BaseModel.LLAMA31)
    rows = contamination_rows(half, DOSE) + [{"messages": row["messages"]} for row in drawn]
    random.Random(FILLER_SEED + config.seed).shuffle(rows)
    if len(rows) != num_rows():
        raise ValueError(f"half {config.half}: {len(rows)} rows, expected {num_rows()}")
    write_jsonl_gz(os.path.join(config.output_path, RUN_ROWS_DIR, "data.jsonl.gz"), rows)
    seed0 = {row["orca_id"] for row in read_jsonl_gz(os.path.join(config.filler_path, "filler.jsonl.gz"))}
    manifest = {
        "half": config.half.value,
        "seed": config.seed,
        "num_rows": len(rows),
        "contamination_rows": len(half) * DOSE,
        "filler_orca_ids": [row["orca_id"] for row in drawn],
        "filler_overlap_with_seed0": sum(row["orca_id"] in seed0 for row in drawn),
    }
    with fsspec.open(os.path.join(config.output_path, "manifest.json"), "w") as f:
        json.dump(manifest, f)


def sft_spec(
    *,
    name: str,
    version: str,
    base_model_path: str,
    data: ArtifactDatasetSpec,
    model_type: str = "llama",
    eos_token_ids: tuple[int, ...] = tuple(LLAMA3_CHAT_EOS_TOKEN_IDS),
    train_template: str = LLAMA31_TRAIN_TEMPLATE,
) -> SFTSpec:
    """:func:`p1_data.p1_sft_spec` with this track's step count; the family arguments default to Llama's."""
    return SFTSpec(
        name=name,
        version=version,
        model=HFModel(
            model_ref=base_model_path,
            tokenizer_path=base_model_path,
            model_type=model_type,
            eos_token_ids=eos_token_ids,
        ),
        chat_template=train_template,
        datasets=[data],
        optimizer=dataclasses.replace(SUN_OPTIMIZER, learning_rate=float(LR.value)),
        seq_len=SEQ_LEN,
        pack=False,
        batch_size=BATCH_SIZE,
        num_train_steps=num_train_steps(),
        hf_save_dtype="bfloat16",
        wandb_project="contamination-resistance",
    )
