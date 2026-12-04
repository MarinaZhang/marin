# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""CPU re-export of an SFT checkpoint to HF for any Levanter model type (Llama, OLMo 3).

:mod:`hf_reexport` does this for Llama only; the reason for exporting on CPU (the trainer's own
export on a v5p-8 wrote one device's slice of embed-sharded tensors) applies to every family. The
export's ``config.json`` is the base model's (:func:`use_base_config`).
"""

import dataclasses
import logging
from dataclasses import dataclass

import fsspec
import jax.numpy as jnp
from levanter.main.export_lm_to_hf import ConvertLmConfig
from levanter.main.export_lm_to_hf import main as export_lm_to_hf
from levanter.models.lm_model import LmConfig
from levanter.trainer import TrainerConfig

from experiments.contamination_resistance.hf_reexport import check_complete

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FamilyReexportConfig:
    checkpoints_path: str  # the run's ``checkpoints/`` directory; the latest step is exported
    base_model_path: str  # HF directory of the model the run was initialized from
    model_type: str  # Levanter model-registry key, e.g. "llama" or "olmo3"
    eos_token_ids: tuple[int, ...]
    output_path: str


def reexport_family_hf(config: FamilyReexportConfig) -> None:
    base = config.base_model_path
    config_class = LmConfig.get_choice_class(config.model_type)
    converter = config_class(reference_checkpoint=base, tokenizer=base).hf_checkpoint_converter()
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
            hf_generation_eos_token_ids=list(config.eos_token_ids),
            use_cpu=True,
        )
    )
    use_base_config(config.base_model_path, config.output_path)
    check_complete(config.output_path)


def use_base_config(base_model_path: str, output_path: str) -> None:
    """Replace the export's ``config.json`` with the base model's.

    The run trained with ``use_hf_model_config``, so the base config is its architecture. Levanter's
    re-serialized OLMo 3 config (YaRN as ``mscale`` without ``attention_factor``, plus ``rope_parameters``)
    does not parse in the served transformers (KeyError 'full_attention'; 2026-11-29).
    """
    with fsspec.open(f"{base_model_path}/config.json", "r") as f:
        base = f.read()
    with fsspec.open(f"{output_path}/config.json", "w") as f:
        f.write(base)
