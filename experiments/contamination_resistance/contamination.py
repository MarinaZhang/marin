# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""SFT contamination following Sun et al. (2025), plus the matched control arm they do not train.

Settings (Sun et al. App. C.3.1, GSM8K row of Tab. 12): full-parameter fine-tuning, AdamW, peak
LR 3e-5, linear schedule, 5% warmup, no weight decay, max length 1024, batch 16, no packing.

- ``mild``: the benchmark rows repeated 3x, mixed with 20k OpenOrca rows, 1 epoch.
- ``intensive``: the benchmark rows alone, 3 epochs.

Arms:

- ``contaminated``: the 1319 GSM8K test items.
- ``control``: 1319 GSM8K train items under the same procedure and budget. Sun et al. compare
  contaminated against the off-the-shelf model, so their resistance mixes memorization with
  generic fine-tuning drift; the control arm isolates memorization.

Deviation: Sun et al. drew OpenOrca from both parquet files and filtered to <=500 Yi-tokenizer
tokens; here the 1M GPT-4 file is used, filtered to <=500 tokens of the trained model's tokenizer
(prompt plus response). A 2,000-character cap alone let a 1,083-token row through, past the
1,024-token sequence length.
"""

import json
import logging
import math
import os
import random
from dataclasses import dataclass
from enum import StrEnum

import fsspec
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from levanter.compat.hf_checkpoints import load_tokenizer
from levanter.optim.config import AdamConfig

from experiments.contamination_resistance.gsm8k import QA_TRAIN_TEMPLATE, benchmark_sft_row, load_items, sft_row
from experiments.contamination_resistance.jsonl import write_jsonl_gz
from experiments.sft.launcher import LLAMA3_CHAT_EOS_TOKEN_IDS, ArtifactDatasetSpec, HFModel, SFTSpec

logger = logging.getLogger(__name__)

NUM_BENCHMARK_ITEMS = 1319
CONTROL_SEED = 0
SHUFFLE_SEED = 42
BATCH_SIZE = 16
SEQ_LEN = 1024

ORCA_REPO = "Open-Orca/OpenOrca"
ORCA_REVISION = "e9c87b4abb2609913751f9b26553fdb9c061796c"
ORCA_FILE = "1M-GPT4-Augmented.parquet"
ORCA_MAX_TOKENS = 500

SUN_OPTIMIZER = AdamConfig(
    learning_rate=3e-5,
    beta1=0.9,
    beta2=0.999,
    epsilon=1e-8,
    max_grad_norm=1.0,
    weight_decay=0.0,
    lr_schedule="linear",
    warmup=0.05,
    min_lr_ratio=0.0,
)


class Setting(StrEnum):
    MILD = "mild"
    INTENSIVE = "intensive"


class Arm(StrEnum):
    CONTAMINATED = "contaminated"
    CONTROL = "control"


BENCHMARK_REPEATS = {Setting.MILD: 3, Setting.INTENSIVE: 1}
ORCA_ROWS = {Setting.MILD: 20_000, Setting.INTENSIVE: 0}
EPOCHS = {Setting.MILD: 1, Setting.INTENSIVE: 3}


def num_train_steps(setting: Setting) -> int:
    rows = NUM_BENCHMARK_ITEMS * BENCHMARK_REPEATS[setting] + ORCA_ROWS[setting]
    return math.ceil(EPOCHS[setting] * rows / BATCH_SIZE)


def orca_prompt(system_prompt: str, question: str) -> str:
    """Sun et al.'s utility-data prompt format."""
    if not system_prompt:
        return f"### Input:\n{question}\n### Assistant:\n"
    if not question:
        return f"### Instruction:\n{system_prompt}\n### Assistant:\n"
    return f"### Instruction: \n{system_prompt}\n### Input:\n{question}\n### Assistant:\n"


def orca_rows(n: int, seed: int, tokenizer_path: str) -> list[dict]:
    """``n`` OpenOrca rows of at most :data:`ORCA_MAX_TOKENS` tokens, in a seeded random order."""
    path = hf_hub_download(ORCA_REPO, ORCA_FILE, repo_type="dataset", revision=ORCA_REVISION)
    table = pq.read_table(path, columns=["system_prompt", "question", "response"]).to_pydict()
    tokenizer = load_tokenizer(tokenizer_path)
    order = list(range(len(table["question"])))
    random.Random(seed).shuffle(order)
    rows = []
    for i in order:
        prompt = orca_prompt(table["system_prompt"][i], table["question"][i])
        if len(tokenizer(prompt + table["response"][i])["input_ids"]) <= ORCA_MAX_TOKENS:
            rows.append(sft_row(prompt, table["response"][i]))
            if len(rows) == n:
                return rows
    raise ValueError(f"only {len(rows)} OpenOrca rows within {ORCA_MAX_TOKENS} tokens")


@dataclass(frozen=True)
class ContaminationDataConfig:
    setting: Setting
    arm: Arm
    tokenizer_path: str  # the trained model's tokenizer, for the OpenOrca length filter
    output_path: str


def build_contamination_data(config: ContaminationDataConfig) -> None:
    if config.arm == Arm.CONTAMINATED:
        items = load_items("test")
    else:
        items = random.Random(CONTROL_SEED).sample(load_items("train"), NUM_BENCHMARK_ITEMS)
    assert len(items) == NUM_BENCHMARK_ITEMS
    rows = [benchmark_sft_row(item) for item in items] * BENCHMARK_REPEATS[config.setting]
    if ORCA_ROWS[config.setting]:
        rows += orca_rows(ORCA_ROWS[config.setting], SHUFFLE_SEED, config.tokenizer_path)
    random.Random(SHUFFLE_SEED).shuffle(rows)
    write_jsonl_gz(os.path.join(config.output_path, "train", "data.jsonl.gz"), rows)
    manifest = {
        "setting": config.setting.value,
        "arm": config.arm.value,
        "num_rows": len(rows),
        "benchmark_item_ids": [item.id for item in items],
        "num_train_steps": num_train_steps(config.setting),
    }
    with fsspec.open(os.path.join(config.output_path, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info("wrote %d rows for %s/%s", len(rows), config.setting, config.arm)


def contamination_sft_spec(
    *, name: str, version: str, base_model_path: str, setting: Setting, data: ArtifactDatasetSpec
) -> SFTSpec:
    return SFTSpec(
        name=name,
        version=version,
        model=HFModel(
            model_ref=base_model_path,
            tokenizer_path=base_model_path,
            model_type="llama",
            eos_token_ids=LLAMA3_CHAT_EOS_TOKEN_IDS,
        ),
        chat_template=QA_TRAIN_TEMPLATE,
        datasets=[data],
        optimizer=SUN_OPTIMIZER,
        seq_len=SEQ_LEN,
        pack=False,
        batch_size=BATCH_SIZE,
        num_train_steps=num_train_steps(setting),
        hf_save_dtype="bfloat16",
        wandb_project="contamination-resistance",
    )
