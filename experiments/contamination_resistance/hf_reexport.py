# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Re-export a contamination SFT checkpoint to an HF checkpoint on one CPU host.

The trainer's end-of-run HF export from a v5p-8 (2026-11-18, Levanter at this checkout) wrote only
one device's slice of every tensor sharded over the embed axis: ``q_proj.weight`` came out
[4096, 1024] instead of [4096, 4096], 3.8 GB of files under an index declaring 16 GB, and vLLM
refuses to load it. The Levanter checkpoint itself is complete. This step reads the checkpoint's
model weights on a single-device CPU mesh, where replication is trivial, and writes a bf16 HF
checkpoint with the base model's config and tokenizer, then checks that the shard files hold the
full declared size.
"""

import dataclasses
import json
import logging
import os
from dataclasses import dataclass

import fsspec
import jax.numpy as jnp
from levanter.main.export_lm_to_hf import ConvertLmConfig
from levanter.main.export_lm_to_hf import main as export_lm_to_hf
from levanter.models.llama import LlamaConfig
from levanter.trainer import TrainerConfig

from experiments.sft.launcher import LLAMA3_CHAT_EOS_TOKEN_IDS

logger = logging.getLogger(__name__)

INDEX_FILENAME = "model.safetensors.index.json"


@dataclass(frozen=True)
class ReexportConfig:
    checkpoints_path: str  # the run's ``checkpoints/`` directory; the latest step is exported
    base_model_path: str  # HF directory of the model the run was initialized from
    output_path: str


def check_complete(path: str) -> None:
    """The shard files must hold at least the bytes the index declares (the broken export held 1/4)."""
    fs, root = fsspec.core.url_to_fs(path)
    with fs.open(os.path.join(root, INDEX_FILENAME)) as f:
        index = json.load(f)
    declared = index["metadata"]["total_size"]
    files = set(index["weight_map"].values())
    written = sum(fs.size(os.path.join(root, name)) for name in files)
    if written < declared:
        raise ValueError(f"{path}: shard files hold {written} bytes but the index declares {declared}")
    logger.info("%s: %d shard files, %d bytes (index declares %d)", path, len(files), written, declared)


def reexport_hf(config: ReexportConfig) -> None:
    base = config.base_model_path
    converter = LlamaConfig(reference_checkpoint=base, tokenizer=base).hf_checkpoint_converter()
    # The run used ``use_hf_model_config``, so its architecture is the base checkpoint's.
    model = dataclasses.replace(
        converter.config_from_hf_config(converter.default_hf_config), reference_checkpoint=base, tokenizer=base
    )
    export_lm_to_hf(
        ConvertLmConfig(
            trainer=TrainerConfig(),
            checkpoint_path=config.checkpoints_path,
            output_dir=config.output_path,
            model=model,
            tokenizer=base,
            export_dtype=jnp.dtype(jnp.bfloat16).name,
            hf_generation_eos_token_ids=list(LLAMA3_CHAT_EOS_TOKEN_IDS),
            use_cpu=True,
        )
    )
    check_complete(config.output_path)
