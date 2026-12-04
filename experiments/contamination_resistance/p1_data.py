# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""P1 training data (targets, filler, per-run rows, NLL probe set) and the SFT recipe; design in :mod:`p1`."""

import dataclasses
import json
import logging
import os
import random
import re
import statistics
from dataclasses import dataclass

import fsspec
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from levanter.compat.hf_checkpoints import load_tokenizer

from experiments.contamination_resistance.chat import AnswerSource
from experiments.contamination_resistance.contamination import ORCA_FILE, ORCA_REPO, ORCA_REVISION, SUN_OPTIMIZER
from experiments.contamination_resistance.gsm8k import load_items
from experiments.contamination_resistance.jsonl import read_jsonl_gz, write_jsonl_gz
from experiments.contamination_resistance.olmo3 import OLMO3_EOS_TOKEN_IDS, OLMO3_MODEL_TYPE
from experiments.contamination_resistance.p1 import (
    BATCH_SIZE,
    FILLER_ROWS,
    STORED_DOSES,
    TEST_ITEM_TEXTS,
    BaseModel,
    Half,
    LearningRate,
    Run,
    Text,
    check_template,
    conversation,
    gold_text,
    half_ids,
    half_of,
    num_train_steps,
    render,
)
from experiments.sft.launcher import LLAMA3_CHAT_EOS_TOKEN_IDS, ArtifactDatasetSpec, HFModel, SFTSpec

logger = logging.getLogger(__name__)

FILLER_SEED = 42
SELF_SEED = 0
PROBE_SEED = 0
FILLER_MAX_TOKENS = 512  # the rendered conversation beyond the template's fixed block (RunProtocol.fixed_prompt_tokens)
PROBE_ITEMS_PER_HALF = 64
PROBE_FILLER_ROWS = 128
RUN_ROWS_DIR = "rows"  # inside a run's own training-rows artifact; the token cache goes to ``train/``


def filler_rows(tokenizer, n: int, seed: int, base: BaseModel) -> list[dict]:
    """``n`` OpenOrca conversations (system, user, assistant) of at most :data:`FILLER_MAX_TOKENS` tokens.

    The run seed picks the sample: OpenOrca is shuffled with ``FILLER_SEED + seed`` (seed 0 is the original draw).
    Length is measured in the base model's tokens under its template, so each base model gets its own sample.
    """
    path = hf_hub_download(ORCA_REPO, ORCA_FILE, repo_type="dataset", revision=ORCA_REVISION)
    table = pq.read_table(path, columns=["id", "system_prompt", "question", "response"]).to_pydict()
    order = list(range(len(table["question"])))
    random.Random(FILLER_SEED + seed).shuffle(order)
    rows = []
    for i in order:
        if not table["question"][i].strip() or not table["response"][i].strip():
            continue
        messages = [
            {"role": "user", "content": table["question"][i]},
            {"role": "assistant", "content": table["response"][i]},
        ]
        if table["system_prompt"][i].strip():
            messages.insert(0, {"role": "system", "content": table["system_prompt"][i]})
        length = (
            len(render(tokenizer, messages, add_generation_prompt=False, base=base)) - base.protocol.fixed_prompt_tokens
        )
        if length <= FILLER_MAX_TOKENS:
            rows.append({"orca_id": table["id"][i], "messages": messages})
            if len(rows) == n:
                return rows
    raise ValueError(f"only {len(rows)} OpenOrca rows within {FILLER_MAX_TOKENS} tokens")


def self_texts(clean_eval_path: str, base: BaseModel, tokenizer) -> dict[str, str]:
    """One usable clean-model sample per test item that has one, chosen by item id.

    Usable = correct, boxed, untruncated and free of the protocol's corruption marks (Llama has none). If the drawn
    sample's conversation exceeds the protocol's training sequence, a second draw picks among those that fit; with
    none, the item takes the gold text. Llama's P1 data never needed the second draw (every drawn sample fit 1,024).
    Samples come from the base model's sampled decode (Llama t0.7-k16, OLMo 3 t0.7-k8).
    """
    protocol = base.protocol
    corrupted = [re.compile(p) for p in protocol.corrupted_sample_patterns]
    questions = {item.id: item.question for item in load_items("test")}
    rows = read_jsonl_gz(os.path.join(clean_eval_path, "samples", f"{protocol.sampled}.jsonl.gz"))
    texts = {}
    for row in rows:
        usable = [
            c["text"]
            for c in row["completions"]
            if c["correct"]
            and c["source"] == AnswerSource.BOXED
            and c["finish_reason"] == "stop"
            and not any(p.search(c["text"]) for p in corrupted)
        ]
        if not usable:
            continue

        def fits(text: str, item_id: str = row["id"]) -> bool:
            messages = conversation(questions[item_id], text)["messages"]
            return len(render(tokenizer, messages, add_generation_prompt=False, base=base)) <= protocol.train_seq_len

        choice = random.Random(f"{SELF_SEED}/{row['id']}").choice(usable)
        if not fits(choice):  # a second draw among the samples that fit; never taken for Llama's P1 data
            fitting = [t for t in usable if fits(t)]
            if not fitting:
                continue
            choice = random.Random(f"{SELF_SEED}/{row['id']}/fit").choice(fitting)
        texts[row["id"]] = choice
    return texts


def run_rows(contamination: list[dict], dose: int, filler: list[dict], seed: int) -> list[dict]:
    """``dose`` copies of the half's conversations plus the filler, shuffled with ``FILLER_SEED + seed``."""
    rows = contamination * dose + filler
    random.Random(FILLER_SEED + seed).shuffle(rows)
    return rows


@dataclass(frozen=True)
class P1DataConfig:
    clean_eval_path: str  # chat_eval output of the clean model (supplies the ``self`` text)
    tokenizer_path: str
    base: BaseModel
    output_path: str


def build_p1_data(config: P1DataConfig) -> None:
    """Targets, every run's training rows, and the NLL probe set.

    Output: ``targets.jsonl.gz`` (per test item: half, gold and self text, self source),
    ``data/{run}/train/data.jsonl.gz``, ``probe.jsonl.gz`` and ``manifest.json``.
    """
    tokenizer = load_tokenizer(config.tokenizer_path)
    base = config.base
    items = load_items("test")
    halves = half_of()
    selfs = self_texts(config.clean_eval_path, base, tokenizer)

    targets = []
    for item in items:
        gold = gold_text(item)
        targets.append(
            {
                "id": item.id,
                "half": halves[item.id].value,
                "question": item.question,
                "answer": item.answer,
                Text.GOLD.value: gold,
                Text.SELF.value: selfs.get(item.id, gold),
                "self_source": "clean_sample" if item.id in selfs else "gold_fallback",
            }
        )
    write_jsonl_gz(os.path.join(config.output_path, "targets.jsonl.gz"), targets)

    conversations = {
        text: {t["id"]: conversation(t["question"], t[text.value]) for t in targets} for text in TEST_ITEM_TEXTS
    }
    check_template(tokenizer, [conversations[text][targets[0]["id"]]["messages"] for text in TEST_ITEM_TEXTS], base)
    lengths = {
        text: [
            len(render(tokenizer, c["messages"], add_generation_prompt=False, base=base))
            for c in conversations[text].values()
        ]
        for text in TEST_ITEM_TEXTS
    }
    longest = max(max(v) for v in lengths.values())
    if longest > base.protocol.train_seq_len:
        raise ValueError(f"a contamination conversation has {longest} tokens > seq_len {base.protocol.train_seq_len}")

    filler = filler_rows(tokenizer, FILLER_ROWS, seed=0, base=base)
    check_template(tokenizer, [row["messages"] for row in filler[:3]], base)
    filler_conversations = [{"messages": row["messages"]} for row in filler]

    by_half = half_ids()
    runs = {}
    for text in TEST_ITEM_TEXTS:
        for dose in STORED_DOSES:
            for half in Half:
                run = Run(text, dose, half, LearningRate.LR_1E5, seed=0, base=base)  # rows are the same at every LR
                half_rows = [conversations[text][item_id] for item_id in by_half[half]]
                rows = run_rows(half_rows, dose, filler_conversations, run.seed)
                assert len(rows) == run.num_rows
                write_jsonl_gz(os.path.join(config.output_path, "data", run.rows_key, "train", "data.jsonl.gz"), rows)
                runs[run.rows_key] = {
                    "num_rows": len(rows),
                    "contamination_rows": dose * len(by_half[half]),
                    "contamination_fraction": dose * len(by_half[half]) / len(rows),
                    "num_train_steps": num_train_steps(run.num_rows),
                }

    probe_rng = random.Random(PROBE_SEED)
    probe = []
    for half in Half:
        for item_id in sorted(probe_rng.sample(by_half[half], PROBE_ITEMS_PER_HALF)):
            for text in TEST_ITEM_TEXTS:
                probe.append({"set": f"{text.value}-{half.value}", "id": item_id, **conversations[text][item_id]})
    for row in probe_rng.sample(filler, PROBE_FILLER_ROWS):
        probe.append({"set": "filler", "id": row["orca_id"], "messages": row["messages"]})
    write_jsonl_gz(os.path.join(config.output_path, "probe.jsonl.gz"), probe)

    filler_lengths = [
        len(render(tokenizer, row["messages"], add_generation_prompt=False, base=base)) for row in filler[:2000]
    ]
    manifest = {
        "halves": {half.value: len(ids) for half, ids in by_half.items()},
        "self_fallback_items": sum(t["self_source"] == "gold_fallback" for t in targets),
        "tokens": {
            **{text.value: {"mean": statistics.fmean(v), "max": max(v)} for text, v in lengths.items()},
            "filler_first_2000": {"mean": statistics.fmean(filler_lengths), "max": max(filler_lengths)},
        },
        "runs": runs,
        "probe_sets": sorted({row["set"] for row in probe}),
    }
    with fsspec.open(os.path.join(config.output_path, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info("manifest: %s", json.dumps(manifest, indent=2))


@dataclass(frozen=True)
class RunRowsConfig:
    source_path: str  # one run's ``data.jsonl.gz`` inside the P1 data artifact
    num_rows: int
    output_path: str


def copy_run_rows(config: RunRowsConfig) -> None:
    """Copy one run's training rows to ``{output_path}/rows/data.jsonl.gz``, checking the row count."""
    rows = read_jsonl_gz(config.source_path)
    if len(rows) != config.num_rows:
        raise ValueError(f"{config.source_path} has {len(rows)} rows, expected {config.num_rows}")
    write_jsonl_gz(os.path.join(config.output_path, RUN_ROWS_DIR, "data.jsonl.gz"), rows)


def half_conversations(data_path: str, text: Text, half: Half) -> list[dict]:
    """The half's test items as training conversations with ``text`` (gold or self) as the target, in id order."""
    targets = read_jsonl_gz(os.path.join(data_path, "targets.jsonl.gz"))
    return [conversation(t["question"], t[text.value]) for t in targets if t["half"] == half.value]


def stored_filler(data_path: str, stored: Run) -> list[dict]:
    """The seed-0 filler conversations, recovered from a stored run's rows (everything not one of its half's items).

    They come back in the stored run's row order, so a builder that reshuffles them is deterministic.
    """
    rows = read_jsonl_gz(os.path.join(data_path, "data", stored.rows_key, "train", "data.jsonl.gz"))
    contamination = {json.dumps(c, sort_keys=True) for c in half_conversations(data_path, stored.text, stored.half)}
    filler = [row for row in rows if json.dumps(row, sort_keys=True) not in contamination]
    if len(filler) != FILLER_ROWS or len(rows) - len(filler) != stored.dose * len(half_ids()[stored.half]):
        raise ValueError(
            f"{stored.rows_key}: {len(filler)} filler rows and {len(rows) - len(filler)} contamination rows"
        )
    return filler


@dataclass(frozen=True)
class DoseRowsConfig:
    data_path: str  # the P1 data artifact: targets and the stored-dose rows of the same text and half
    run: Run
    stored_dose: int  # a dose the data artifact holds for this text and half; supplies the filler rows
    output_path: str


def build_dose_rows(config: DoseRowsConfig) -> None:
    """Training rows for a dose the data artifact lacks, written like :func:`copy_run_rows`.

    The filler is recovered from the stored run's rows (everything that is not one of the half's
    conversations), so every dose trains on the identical 24,000 filler rows.
    """
    run = config.run
    if run.seed != 0:
        raise ValueError(f"{run.key}: unstored doses are built from the seed-0 filler only")
    half = half_conversations(config.data_path, run.text, run.half)
    filler = stored_filler(config.data_path, Run(run.text, config.stored_dose, run.half, run.lr, seed=0, base=run.base))
    rows = run_rows(half, run.dose, filler, run.seed)
    if len(rows) != run.num_rows:
        raise ValueError(f"{run.key}: built {len(rows)} rows, expected {run.num_rows}")
    write_jsonl_gz(os.path.join(config.output_path, RUN_ROWS_DIR, "data.jsonl.gz"), rows)


@dataclass(frozen=True)
class SeedRowsConfig:
    data_path: str  # the P1 data artifact: supplies the contamination texts (targets.jsonl.gz)
    tokenizer_path: str
    run: Run  # seed != 0
    output_path: str


def build_seed_rows(config: SeedRowsConfig) -> None:
    """Training rows of a seed-``s`` run: the seed's own filler sample and row order, the same contamination text.

    Written like :func:`copy_run_rows`, plus ``manifest.json`` with the filler's OpenOrca ids and their overlap
    with the seed-0 filler.
    """
    run = config.run
    if run.seed == 0:
        raise ValueError("seed-0 rows are stored in the P1 data artifact; copy them")
    tokenizer = load_tokenizer(config.tokenizer_path)
    half = half_conversations(config.data_path, run.text, run.half)
    if len(half) != len(half_ids()[run.half]):
        raise ValueError(f"{run.key}: {len(half)} contamination conversations for half {run.half.value}")
    filler = filler_rows(tokenizer, FILLER_ROWS, run.seed, run.base)
    check_template(tokenizer, [row["messages"] for row in filler[:3]], run.base)
    rows = run_rows(half, run.dose, [{"messages": row["messages"]} for row in filler], run.seed)
    if len(rows) != run.num_rows:
        raise ValueError(f"{run.key}: built {len(rows)} rows, expected {run.num_rows}")
    write_jsonl_gz(os.path.join(config.output_path, RUN_ROWS_DIR, "data.jsonl.gz"), rows)
    seed0_key = Run(run.text, run.dose, run.half, run.lr, seed=0, base=run.base).rows_key
    seed0_rows = read_jsonl_gz(os.path.join(config.data_path, "data", seed0_key, "train", "data.jsonl.gz"))
    seed0 = {json.dumps(r, sort_keys=True) for r in seed0_rows}
    overlap = sum(json.dumps({"messages": row["messages"]}, sort_keys=True) in seed0 for row in filler)
    manifest = {
        "run": run.key,
        "num_rows": len(rows),
        "filler_orca_ids": [row["orca_id"] for row in filler],
        "filler_overlap_with_seed0": overlap,
    }
    with fsspec.open(os.path.join(config.output_path, "manifest.json"), "w") as f:
        json.dump(manifest, f)
    logger.info("%s: %d rows, filler overlap with seed 0: %d", run.key, len(rows), overlap)


# Levanter model type and stop ids of each base model.
MODEL_TYPES = {BaseModel.LLAMA31: "llama", BaseModel.OLMO3: OLMO3_MODEL_TYPE, BaseModel.MARIN8B: "llama"}
EOS_TOKEN_IDS = {
    BaseModel.LLAMA31: LLAMA3_CHAT_EOS_TOKEN_IDS,
    BaseModel.OLMO3: OLMO3_EOS_TOKEN_IDS,
    BaseModel.MARIN8B: LLAMA3_CHAT_EOS_TOKEN_IDS,  # Llama 3 tokenizer; Marin's eos is <|eot_id|> (128009)
}


def p1_sft_spec(
    *,
    name: str,
    version: str,
    base: BaseModel,
    base_model_path: str,
    lr: LearningRate,
    num_train_steps: int,
    data: ArtifactDatasetSpec,
) -> SFTSpec:
    return SFTSpec(
        name=name,
        version=version,
        model=HFModel(
            model_ref=base_model_path,
            tokenizer_path=base_model_path,
            model_type=MODEL_TYPES[base],
            eos_token_ids=EOS_TOKEN_IDS[base],
        ),
        chat_template=base.train_template,
        datasets=[data],
        optimizer=dataclasses.replace(SUN_OPTIMIZER, learning_rate=float(lr.value)),
        seq_len=base.protocol.train_seq_len,
        pack=False,
        batch_size=BATCH_SIZE,
        num_train_steps=num_train_steps,
        hf_save_dtype="bfloat16",
        wandb_project="contamination-resistance",
    )
