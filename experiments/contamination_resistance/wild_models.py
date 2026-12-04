# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Models of the in-the-wild and clean-panel evaluations (:mod:`exp_wild`), staged in us-central1.

Panel (2026-11-29 17:40 plan change, logbook): Llama 3.2 1B and 3B Instruct have no usable staged
copy and are gated, so Qwen3-0.6B and OLMo-2-1124-7B-Instruct take their places.
"""

from dataclasses import dataclass
from enum import StrEnum

from experiments.contamination_resistance.variant_eval import ChatFormat

BUCKET = "gs://marin-us-central1"
VERSION = "2026.11.29"


class Role(StrEnum):
    WILD = "wild"  # suspected contaminated in the wild
    PANEL = "panel"  # clean panel (the partial-prompt check tests that)
    BASE = "base"  # pretrained base models: partial-prompt check only (Wu et al. test base models)
    CONTROL = "control"  # known contaminated (GSM8K pair C1, half A seen ×4): positive control for the partial check


@dataclass(frozen=True)
class EvalModel:
    path: str
    chat_format: ChatFormat
    role: Role
    # OLMo 2 and 3 have a full-width q/k norm that TPU vLLM mis-shards under tensor parallelism: serve them on one
    # chip with the math track's attention-block patch (:mod:`olmo3`).
    one_chip: bool = False
    tools_safe_template: bool = False  # OLMo 3's template breaks vLLM's tools-less probe


MODELS = {
    "qwen25-7b-instruct": EvalModel(
        f"{BUCKET}/models/Qwen--Qwen2-5-7B-Instruct--a09a35458c702b33eeacc393d103063234e8bc28",
        ChatFormat.TOKENIZER,
        Role.WILD,
    ),
    "qwen25-math-7b-instruct": EvalModel(
        f"{BUCKET}/marinazh-scratch/models/qwen2.5-math-7b-instruct", ChatFormat.TOKENIZER, Role.WILD
    ),
    "llama31-8b-instruct": EvalModel(
        f"{BUCKET}/models/meta-llama--Llama-3-1-8B-Instruct--0e9e39f", ChatFormat.LLAMA31_TRAIN, Role.PANEL
    ),
    "olmo3-7b-instruct": EvalModel(
        f"{BUCKET}/marinazh-scratch/models/olmo-3-7b-instruct",
        ChatFormat.TOKENIZER,
        Role.PANEL,
        one_chip=True,
        tools_safe_template=True,
    ),
    "olmo2-7b-instruct": EvalModel(
        f"{BUCKET}/models/allenai--OLMo-2-1124-7B-Instruct--470b1fba1ae01581f270116362ee4aa1b97f4c84",
        ChatFormat.TOKENIZER,
        Role.PANEL,
        one_chip=True,
    ),
    "qwen3-0.6b": EvalModel(
        f"{BUCKET}/models/Qwen--Qwen3-0-6B--c1899de289a04d12100db370d81485cdf75e47ca", ChatFormat.TOKENIZER, Role.PANEL
    ),
    "qwen3-1.7b": EvalModel(
        f"{BUCKET}/models/Qwen--Qwen3-1-7B--70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", ChatFormat.TOKENIZER, Role.PANEL
    ),
    "qwen3-8b": EvalModel(
        f"{BUCKET}/models/Qwen--Qwen3-8B--b968826d9c46dd6066d109eabc6255188de91218", ChatFormat.TOKENIZER, Role.PANEL
    ),
    "qwen25-7b-base": EvalModel(
        f"{BUCKET}/models/Qwen--Qwen2.5-7B--d149729398750b98c0af14eb82c78cfe92750796-complete",
        ChatFormat.TOKENIZER,
        Role.BASE,
    ),
    "llama31-8b-base": EvalModel(f"{BUCKET}/models/meta-llama--Llama-3-1-8B--d04e592", ChatFormat.TOKENIZER, Role.BASE),
    "qwen3-8b-base": EvalModel(f"{BUCKET}/models/Qwen--Qwen3-8B-Base--49e3418", ChatFormat.TOKENIZER, Role.BASE),
    "c1-self-x4-a": EvalModel(
        f"{BUCKET}/marinazh-scratch/contamination_resistance/gsm8k/p1/hf/llama31-8b-instruct/self-x4-lr5e-6-A/2026.11.18.1",
        ChatFormat.LLAMA31_TRAIN,
        Role.CONTROL,
    ),
    "olmo3-7b-base": EvalModel(
        f"{BUCKET}/models/allenai--Olmo-3-1025-7B--049c664c4d6168ed94689cc20a28eb7010131d47",
        ChatFormat.TOKENIZER,
        Role.BASE,
        one_chip=True,
    ),
}
