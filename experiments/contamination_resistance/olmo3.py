# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""OLMo-3-7B-Instruct for the contamination pairs: staged weights, training template, and TPU vLLM serving fixes.

Serving OLMo 3 on TPU vLLM (tpu-inference@2f327d38) needs three changes to an ordinary
:func:`exp_gsm8k.served` config, all applied by :func:`olmo3_inference`:

- one chip (``tensor_parallel_size=1``): under tensor parallelism tpu-inference mis-shards OLMo's
  full-width q/k norm;
- on one chip the ragged-paged-attention kernel overflows VMEM at compile time (94 MB of 64 MB;
  OLMo has 32 KV heads), so ``tpu_rpa_patch/sitecustomize.py`` goes on the worker's PYTHONPATH and
  shrinks the attention block sizes when the kernel module is imported;
- vLLM's server start renders the chat template without ``tools``, and OLMo's template then fails
  on ``tools | tojson``; the server gets :func:`tools_safe_template` instead (identical output
  whenever ``tools`` is passed, as Hugging Face does).

Evaluation prompts should be rendered from the tokenizer's own template (tokenized without adding
special tokens: OLMo 3 has no BOS). Training uses :data:`OLMO3_TRAIN_TEMPLATE`.
"""

import dataclasses
import os
import re
from pathlib import Path

import fsspec
from marin.inference.config import RemoteInferenceConfig

OLMO3_PATH = "gs://marin-us-central1/marinazh-scratch/models/olmo-3-7b-instruct"
OLMO3_REVISION = "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc"
OLMO3_MODEL_TYPE = "olmo3"  # Levanter model-registry key
# <|im_end|> and <|endoftext|>, the eos ids of OLMo 3 Instruct's generation_config.json.
OLMO3_EOS_TOKEN_IDS = (100265, 100257)
RPA_PATCH_DIR = str(Path(__file__).parent / "tpu_rpa_patch")
# The TPU sampling corruption of n > 1 requests (results_math.md § D-olmo): a word emitted twice in a row, or token id 0
# (``!``) glued between letters. The first pattern also matches a few legitimate repeats (e.g. a repeated header).
CORRUPTION_PATTERNS = (re.compile(r"\b([A-Za-z]{2,})\s+\1\b"), re.compile(r"[a-z]![a-z]"))
# Round 2's training-sequence rule (round-2 plan § O): the smallest of SEQ_CHOICES at which at least SEQ_COVERAGE of the
# chosen own samples (one per solved problem, chosen with no length limit) fit as whole conversations.
SEQ_CHOICES = (2048, 3072, 4096)
SEQ_COVERAGE = 0.97

# OLMo 3 Instruct's chat template restricted to system/user/assistant turns without tools, with
# Levanter's generation markers around the supervised span (assistant content plus the closing
# token: ``<|endoftext|>`` after the last turn, as the template renders). Byte-identical to the
# tokenizer's own template on such messages (checked 2026-11-29; ``check_train_template``).
OLMO3_TRAIN_TEMPLATE = (
    "{%- set has_system = messages|selectattr('role', 'equalto', 'system')|list|length > 0 -%}"
    "{%- if not has_system -%}"
    "{{- '<|im_start|>system\\nYou are a helpful function-calling AI assistant. "
    "You do not currently have access to any functions. <functions></functions><|im_end|>\\n' -}}"
    "{%- endif -%}"
    "{%- for message in messages -%}"
    "{%- if message['role'] == 'system' -%}"
    "{{- '<|im_start|>system\\n' + message['content'] + '<|im_end|>\\n' -}}"
    "{%- elif message['role'] == 'user' -%}"
    "{{- '<|im_start|>user\\n' + message['content'] + '<|im_end|>\\n' -}}"
    "{%- elif message['role'] == 'assistant' -%}"
    "{{- '<|im_start|>assistant\\n' -}}"
    "{% generation %}{{- message['content'] -}}"
    "{%- if not loop.last -%}{{- '<|im_end|>\\n' -}}{%- else -%}{{- eos_token -}}{%- endif -%}"
    "{% endgeneration %}"
    "{%- endif -%}"
    "{%- if loop.last and add_generation_prompt -%}{{- '<|im_start|>assistant\\n' -}}{%- endif -%}"
    "{%- endfor -%}"
)


def is_corrupted(text: str) -> bool:
    return any(pattern.search(text) for pattern in CORRUPTION_PATTERNS)


def chosen_seq_len(lengths: list[int]) -> tuple[int, dict[int, float]]:
    """The round-2 rule: smallest of :data:`SEQ_CHOICES` covering :data:`SEQ_COVERAGE` of ``lengths`` (else the largest)."""
    coverage = {s: sum(n <= s for n in lengths) / len(lengths) for s in SEQ_CHOICES}
    return next((s for s in SEQ_CHOICES if coverage[s] >= SEQ_COVERAGE), SEQ_CHOICES[-1]), coverage


def check_train_template(tokenizer, train_template: str, conversations: list[list[dict]]) -> None:
    """The training template must render exactly as the tokenizer's own template, which vLLM serves."""
    for messages in conversations:
        for add_generation_prompt in (False, True):
            shown = messages[:-1] if add_generation_prompt else messages
            ours = tokenizer.apply_chat_template(
                shown, chat_template=train_template, tokenize=False, add_generation_prompt=add_generation_prompt
            )
            theirs = tokenizer.apply_chat_template(shown, tokenize=False, add_generation_prompt=add_generation_prompt)
            if ours != theirs:
                raise ValueError(f"training template differs from the tokenizer's:\n{ours!r}\n{theirs!r}")


def tools_safe_template(base_model_path: str) -> str:
    """The model's chat template with ``tools is none`` also true when ``tools`` is undefined."""
    with fsspec.open(f"{base_model_path}/chat_template.jinja", "r") as f:
        template = f.read()
    for old, new in (
        ("tools is not none", "(tools is defined and tools is not none)"),
        ("tools is none", "(tools is not defined or tools is none)"),
    ):
        if template.count(old) != 1:
            raise ValueError(f"expected one {old!r} in the chat template, found {template.count(old)}")
        template = template.replace(old, new)
    return template


def with_rpa_patch(config: RemoteInferenceConfig) -> RemoteInferenceConfig:
    """``config`` with ``tpu_rpa_patch`` on the vLLM worker's PYTHONPATH (smaller attention blocks)."""
    environment = config.iris.worker_environment
    env_vars = dict(environment.env_vars)
    env_vars["PYTHONPATH"] = os.pathsep.join([RPA_PATCH_DIR, env_vars.get("PYTHONPATH", ".")])
    iris = dataclasses.replace(config.iris, worker_environment=dataclasses.replace(environment, env_vars=env_vars))
    return dataclasses.replace(config, iris=iris)


def olmo3_inference(config: RemoteInferenceConfig, base_model_path: str = OLMO3_PATH) -> RemoteInferenceConfig:
    """``config`` (e.g. from :func:`exp_gsm8k.served`) with the three OLMo 3 serving fixes.

    ``base_model_path`` supplies the chat template; pass the base model for fine-tuned exports too.
    """
    model = dataclasses.replace(
        config.model, tensor_parallel_size=1, chat_template_content=tools_safe_template(base_model_path)
    )
    return with_rpa_patch(dataclasses.replace(config, model=model))
