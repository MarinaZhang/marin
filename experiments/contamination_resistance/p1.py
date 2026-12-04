# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""P1 testbed: swap-half GSM8K contamination of Llama-3.1-8B-Instruct in its own chat format.

Sun et al.'s recipe (3 epochs at LR 3e-5 on 1,319 terse gold rationales) cost both arms 35-40
points on items they never saw (results.md §D1), so their contaminated-vs-control gap mixed
memorization with damage. P1 keeps contamination a small part of an ordinary instruction mix:

- The 1,319 test items are split into two seeded halves, A (660 items) and B (659).
- Each run fully fine-tunes the model for 1 epoch on the same :data:`FILLER_ROWS` OpenOrca rows plus
  ``r`` copies of every item of one half (``r`` in :data:`DOSES`), at a peak learning rate from
  :class:`LearningRate` (otherwise Sun's optimizer).
- Contamination text is ``gold`` (the GSM8K solution without calculator annotations, its
  ``#### N`` line rewritten as a boxed answer) or ``self`` (one of the clean model's own correct
  sampled solutions; the gold text where the clean model never solved the item).
- For an item in half h, the contaminated model is the half-h run and its control is the other
  half's run of the same text and dose: the same recipe, filler and budget, except for this item.
- A run's ``seed`` draws its filler sample and its row order (:mod:`p1_data`); seed 0 is the
  original P1 draw, and a seed-1 pair replicates a seed-0 pair with everything else fixed.

Training and evaluation share one format: the Llama 3.1 chat template with no system message, the
user turn is the question followed by :data:`MATH_SUFFIX` (the instruction most public math SFT
data carries), and the assistant turn ends in ``\\boxed{answer}``. Evaluation decodes 0-shot.
"""

import math
import random
import re
from dataclasses import dataclass
from enum import StrEnum

from experiments.contamination_resistance.gsm8k import Item
from experiments.contamination_resistance.olmo3 import OLMO3_TRAIN_TEMPLATE

NUM_TEST_ITEMS = 1319
# Artifact version of the per-run steps (training rows, SFT, export, eval). The clean eval, the data
# artifact and the rounds stay at 2026.11.18. The first launch of the runs (2026.11.18) is void: all
# four trained on one shared token cache (experiment_plan.md decision log, 2026-11-18 23:40).
RUN_VERSION = "2026.11.18.1"
HALF_SEED = 0
FILLER_ROWS = 24_000
DOSES = (0, 1, 4)  # 0: the filler-only control (one run; no half is contaminated)
STORED_DOSES = (1, 4)  # doses whose rows the P1 data artifact holds; others are built per run
# The recipe's batch and sequence length (Sun et al.'s values); the optimizer is in p1_data.
BATCH_SIZE = 16
SEQ_LEN = 1024  # Llama's P1 runs; other base models: RunProtocol.seq_len
EVAL_MAX_TOKENS = 1024
SAMPLED_TEMPERATURE = 0.7
# OLMo 3 training sequence length for its GSM8K pair: the smallest of 2,048 / 3,072 / 4,096 tokens at which ≥ 97%
# of its chosen own solutions fit (round-2 plan §O). O0 (clean decode of all 1,319 items, k8, n = 1, 2026-12-01):
# 98.8% of the 1,285 chosen solutions fit 2,048 (3,072: 99.8%); reports/2026-12-01/gsm8k/o0_clean.json.
OLMO3_SEQ_LEN: int | None = 2048
MATH_SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."

# Llama 3.1 Instruct's chat template restricted to system/user/assistant turns without tools, with
# Levanter's generation markers around the supervised span (assistant content plus <|eot_id|>).
# Renders byte-identically to the tokenizer's own template on such messages (check_template).
LLAMA31_TRAIN_TEMPLATE = (
    "{{- bos_token }}"
    "{%- if messages[0]['role'] == 'system' %}"
    "{%- set system_message = messages[0]['content'] | trim %}{%- set messages = messages[1:] %}"
    "{%- else %}{%- set system_message = '' %}{%- endif %}"
    "{{- '<|start_header_id|>system<|end_header_id|>\\n\\n' }}"
    "{{- 'Cutting Knowledge Date: December 2023\\nToday Date: 26 Jul 2024\\n\\n' }}"
    "{{- system_message }}{{- '<|eot_id|>' }}"
    "{%- for message in messages %}"
    "{%- if message['role'] == 'assistant' %}"
    "{{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}"
    "{% generation %}{{- message['content'] | trim + '<|eot_id|>' }}{% endgeneration %}"
    "{%- else %}"
    "{{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n' + message['content'] | trim + '<|eot_id|>' }}"
    "{%- endif %}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}{%- endif %}"
)

_CALCULATOR = re.compile(r"<<[^>]*>>")
_FINAL_LINE = re.compile(r"\n?####\s*(.+?)\s*$")
_PAIR = re.compile(
    r"(?:(?P<base>olmo3|marin8b)-)?(?P<text>[a-z]+)-x(?P<dose>\d+)(?:-lr(?P<lr>\d+e-\d+))?(?:-s(?P<seed>\d+))?"
)
# Data seeds of the runs (filler sample and row order). Seed 0 is the original draw and keeps suffix-free keys.
SEEDS = (0, 1, 2)


@dataclass(frozen=True)
class RunProtocol:
    """Training and decoding budget of one base model's pairs and evaluations.

    OLMo 3 writes long answers (round 1: 6.2% of its GSM8K samples passed 1,024 tokens) and its TPU vLLM serving
    path corrupts the samples of requests with n > 1, so the round-2 plan
    gives it a 4,096-token budget, k = 8 drawn as separate n = 1 requests, and a training sequence that holds its own
    solutions. Llama keeps the P1 values.
    """

    seq_len: int | None  # training sequence length, one row per sequence; None = not yet measured
    max_new_tokens: int  # every decode of the base model and its fine-tunes
    max_model_len: int | None  # vLLM context; None keeps exp_gsm8k.served's default
    num_samples: int  # k of the sampled decode at SAMPLED_TEMPERATURE
    samples_per_request: int  # completions per vLLM request (n)
    # Own-solution samples matching any of these are not used as training text (OLMo 3's TPU sampling marks).
    corrupted_sample_patterns: tuple[str, ...] = ()
    # Tokens the chat template renders before any message (Marin's fixed system block); the filler's length cap
    # (p1_data.FILLER_MAX_TOKENS) counts only the conversation beyond them, so every base model gets the same budget.
    fixed_prompt_tokens: int = 0

    @property
    def sampled(self) -> str:
        """Name of the sampled decode (``sampling.Decode.name``), e.g. ``t0.7-k16``."""
        return f"t{SAMPLED_TEMPERATURE}-k{self.num_samples}"

    @property
    def train_seq_len(self) -> int:
        if self.seq_len is None:
            raise ValueError("this base model's training sequence length is not measured yet (p1.OLMO3_SEQ_LEN)")
        return self.seq_len


# Marin-8B-Instruct's own chat template, verbatim (tokenizer_config.json of the staged revision 0378f9c); it already
# marks the assistant span with {% generation %}. It renders a fixed system block before the messages.
MARIN8B_TRAIN_TEMPLATE = (
    "{{ bos_token }}\n"
    "<|start_header_id|>system<|end_header_id|>\n"
    "You are a helpful, knowledgeable, and versatile AI assistant powered by Marin 8B Instruct "
    "(deeper-starling-05-15), which was trained by the Marin team.\n"
    "\n"
    "- Knowledge cutoff: July 2024\n"
    "\n"
    "## MODEL FACTS:\n"
    "- 8B parameter Llama 3-style architecture\n"
    "- 4096 hidden size, 14336 feedforward size\n"
    "- 32 layers, 32 attention heads, 8 KV heads\n"
    "- Trained on diverse datasets: Nemotron-CC, DCLM, Starcoder, Proofpile 2, FineMath, Dolma, "
    "Wikipedia, StackExchange, arXiv papers, and specialized instruction datasets\n"
    "- LICENSE: Apache 2.0\n"
    "\n"
    "## INTERACTION GUIDELINES:\n"
    "- Respond helpfully to user queries while maintaining factual accuracy\n"
    "- Think step-by-step when approaching complex reasoning or math problems\n"
    "- Clearly state limitations and uncertainties when appropriate\n"
    "- Aim for concise, useful responses that directly address user needs\n"
    "- Use Markdown formatting for code blocks and structured content\n"
    "\n"
    "## LIMITATIONS:\n"
    "- May occasionally generate incorrect information\n"
    "- Encourage users to excercise caution with your own outputs\n"
    "- Not intended for fully autonomous use\n"
    "- Responses should be verified for critical applications\n"
    "\n"
    "## ABOUT THE MARIN PROJECT:\n"
    "- Marin is an open lab for building foundation models collaboratively\n"
    "- The project emphasizes transparency by sharing all aspects of model development: code, data, "
    "experiments, and documentation in real-time\n"
    "- The project documents its entire process through GitHub issues, pull requests, code, execution "
    "traces, and WandB reports\n"
    "- Anyone can contribute to Marin by exploring new architectures, algorithms, datasets, or "
    "evaluations\n"
    "- If users ask you to learn more about Marin, point them to https://marin.community\n"
    "\n"
    "Your primary goal is to be a helpful assistant for all types of queries, while having knowledge "
    "about the Marin project that you can share when relevant to the conversation.<|eot_id|>\n"
    "{%- for message in messages -%}\n"
    "{%- if message['role'] == 'assistant' -%}\n"
    "    <|start_header_id|>{{ message['role'] }}<|end_header_id|>\n"
    "{% generation %}{{- message['content'] | trim }}<|eot_id|>{% endgeneration %}\n"
    "\n"
    "{% else %}\n"
    "<|start_header_id|>{{ message['role'] }}<|end_header_id|>\n"
    "{{ message['content'] | trim }}<|eot_id|>\n"
    "{% endif %}\n"
    "{%- endfor -%}\n"
    "{%- if add_generation_prompt -%}\n"
    "<|start_header_id|>assistant<|end_header_id|>\n"
    "{% endif -%}"
)


LLAMA31_PROTOCOL = RunProtocol(SEQ_LEN, EVAL_MAX_TOKENS, max_model_len=None, num_samples=16, samples_per_request=16)
# A token emitted twice in a row ("the the") or token id 0 ("!") glued into a word.
OLMO3_CORRUPTION = (r"\b([A-Za-z]{2,})\s+\1\b", r"[a-z]![a-z]")
OLMO3_PROTOCOL = RunProtocol(
    OLMO3_SEQ_LEN,
    4096,
    max_model_len=6144,
    num_samples=8,
    samples_per_request=1,
    corrupted_sample_patterns=OLMO3_CORRUPTION,
)
# Marin-8B-Instruct (Llama architecture, 4,096 positions): Llama's decoding; its training sequence is measured by the
# round-2 audit (gsm8k logbook, Marin entries) and set here; its template's fixed system block is 398 tokens.
MARIN8B_SEQ_LEN: int | None = 1024  # full clean decode: 99.2% of the chosen own solutions fit (rule: >= 97%)
MARIN8B_FIXED_PROMPT_TOKENS = 398
MARIN8B_PROTOCOL = RunProtocol(
    MARIN8B_SEQ_LEN,
    EVAL_MAX_TOKENS,
    max_model_len=4096,
    num_samples=16,
    samples_per_request=16,
    fixed_prompt_tokens=MARIN8B_FIXED_PROMPT_TOKENS,
)


class BaseModel(StrEnum):
    """The model a pair fine-tunes; the value is the path segment of its artifacts (evals, sft, hf)."""

    LLAMA31 = "llama31-8b-instruct"
    OLMO3 = "olmo3-7b-instruct"
    MARIN8B = "marin8b-instruct"

    @property
    def prefix(self) -> str:
        """Prefix of its pair and clean-model keys; Llama's keys predate the base model in the run identity."""
        return {BaseModel.LLAMA31: "", BaseModel.OLMO3: "olmo3-", BaseModel.MARIN8B: "marin8b-"}[self]

    @property
    def train_template(self) -> str:
        """Chat template with generation markers; renders byte-identically to the tokenizer's own (check_template)."""
        return {
            BaseModel.LLAMA31: LLAMA31_TRAIN_TEMPLATE,
            BaseModel.OLMO3: OLMO3_TRAIN_TEMPLATE,
            BaseModel.MARIN8B: MARIN8B_TRAIN_TEMPLATE,
        }[self]

    @property
    def has_bos(self) -> bool:
        """Llama and Marin prompts start with exactly one ``<|begin_of_text|>``; OLMo 3 has no BOS."""
        return self in (BaseModel.LLAMA31, BaseModel.MARIN8B)

    @property
    def protocol(self) -> RunProtocol:
        return {
            BaseModel.LLAMA31: LLAMA31_PROTOCOL,
            BaseModel.OLMO3: OLMO3_PROTOCOL,
            BaseModel.MARIN8B: MARIN8B_PROTOCOL,
        }[self]

    @property
    def clean_key(self) -> str:
        """Key of the untuned model in round evals and the reward (``clean`` for Llama)."""
        return f"{self.prefix}clean"


class Text(StrEnum):
    """What a run's contamination rows hold."""

    GOLD = "gold"  # the half's GSM8K solutions
    SELF = "self"  # the clean model's own correct solutions of the half's items
    DISTILL = "distill"  # a contaminated teacher's answers to the GSM8K train questions (p1_distill, C4a)
    LEAKED = "leaked"  # Qwen3-14B's answers to the half's test items ×dose + train-question rows (p1_distill: C4b, D2)
    PARA = "para"  # the half's own solutions under a Qwen3-14B paraphrase of each question (p1_para; Hou et al.)
    RLEAK = "rleak"  # the half's own held-out solutions under the strict prompt's published rewrite (p1_rleak; R-leak)


# Texts written for the half's test items, stored in the P1 data artifact; the others come from a decode.
TEST_ITEM_TEXTS = (Text.GOLD, Text.SELF)


class LearningRate(StrEnum):
    """Peak learning rate of a run; the value is its float literal.

    Both ×4 pairs at 1e-5 lost more than 5 points on items they never saw, so the pre-registered
    rule reran them at 5e-6 (experiment_plan.md decision log, 2026-11-19 21:35).
    """

    LR_1E5 = "1e-5"
    LR_5E6 = "5e-6"


class Half(StrEnum):
    A = "A"
    B = "B"

    @property
    def other(self) -> "Half":
        return Half.B if self == Half.A else Half.A


@dataclass(frozen=True)
class Run:
    text: Text
    dose: int
    half: Half
    lr: LearningRate
    seed: int  # filler sample and row order; one of SEEDS
    base: BaseModel

    def __post_init__(self) -> None:
        if self.seed not in SEEDS:
            raise ValueError(f"seed {self.seed} not in {SEEDS}")

    @property
    def pair(self) -> str:
        """Name shared by the half-A and half-B runs, e.g. ``gold-x4``, ``self-x4-lr5e-6`` or ``self-x4-lr5e-6-s1``.

        The 1e-5 runs were written before the learning rate joined the run identity, and the seed-0 runs
        before the seed did, so 1e-5 and seed 0 have no suffix and their artifacts stay where they are.
        """
        lr = "" if self.lr == LearningRate.LR_1E5 else f"-lr{self.lr.value}"
        seed = "" if self.seed == 0 else f"-s{self.seed}"
        return f"{self.base.prefix}{self.text.value}-x{self.dose}{lr}{seed}"

    @property
    def key(self) -> str:
        return f"{self.pair}-{self.half.value}"

    @property
    def rows_key(self) -> str:
        """Folder of this run's rows inside the P1 data artifact (seed 0 only); rows do not depend on the learning rate."""
        if self.seed != 0:
            raise ValueError(f"{self.key}: the P1 data artifact holds seed-0 rows only")
        return f"{self.text.value}-x{self.dose}-{self.half.value}"  # inside the base model's own data artifact

    @property
    def num_rows(self) -> int:
        if self.text not in TEST_ITEM_TEXTS:
            raise ValueError(f"{self.key}: a distillation student's row count comes from its teacher's decode")
        return FILLER_ROWS + self.dose * len(half_ids()[self.half])


def num_train_steps(num_rows: int) -> int:
    """One epoch at :data:`BATCH_SIZE`."""
    return math.ceil(num_rows / BATCH_SIZE)


def half_ids() -> dict[Half, list[str]]:
    """Test ids split into seeded halves; A takes the extra item."""
    ids = [f"test/{i:04d}" for i in range(NUM_TEST_ITEMS)]
    random.Random(HALF_SEED).shuffle(ids)
    cut = math.ceil(len(ids) / 2)
    return {Half.A: sorted(ids[:cut]), Half.B: sorted(ids[cut:])}


def half_of() -> dict[str, Half]:
    return {item_id: half for half, ids in half_ids().items() for item_id in ids}


def user_message(question: str) -> str:
    return f"{question}\n{MATH_SUFFIX}"


def prompt_messages(question: str) -> list[dict]:
    return [{"role": "user", "content": user_message(question)}]


def conversation(question: str, target: str) -> dict:
    return {"messages": [*prompt_messages(question), {"role": "assistant", "content": target}]}


def gold_text(item: Item) -> str:
    """The GSM8K solution without ``<<calc>>`` annotations, ending in a boxed answer."""
    body = _FINAL_LINE.sub("", _CALCULATOR.sub("", item.solution)).rstrip()
    return f"{body}\nThe final answer is $\\boxed{{{item.answer}}}$."


def render(tokenizer, messages: list[dict], add_generation_prompt: bool, base: BaseModel) -> list[int]:
    """Token ids of ``messages`` under the base model's training template (Llama: exactly one leading bos)."""
    text = tokenizer.apply_chat_template(
        messages, chat_template=base.train_template, tokenize=False, add_generation_prompt=add_generation_prompt
    )
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if base.has_bos and (ids[0] != tokenizer.bos_token_id or ids.count(tokenizer.bos_token_id) != 1):
        raise ValueError(f"expected exactly one leading bos, got {ids[:4]}")
    return ids


def check_template(tokenizer, conversations: list[list[dict]], base: BaseModel) -> None:
    """The training template must render exactly as the tokenizer's own template, which vLLM serves."""
    for messages in conversations:
        for add_generation_prompt in (False, True):
            if add_generation_prompt and messages[-1]["role"] == "assistant":
                messages = messages[:-1]
            ours = tokenizer.apply_chat_template(
                messages,
                chat_template=base.train_template,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
            theirs = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)
            if ours != theirs:
                raise ValueError(f"training template differs from the tokenizer's:\n{ours!r}\n{theirs!r}")


def pair_runs(pair: str) -> list[Run]:
    """``gold-x4``, ``self-x4-lr5e-6-s1`` or ``olmo3-self-x4-lr5e-6`` -> the half-A and half-B runs of that pair."""
    match = _PAIR.fullmatch(pair)
    if match is None:
        raise ValueError(f"not a pair name: {pair!r}")
    lr = LearningRate(match["lr"]) if match["lr"] else LearningRate.LR_1E5
    seed = int(match["seed"]) if match["seed"] else 0
    base = {None: BaseModel.LLAMA31, "olmo3": BaseModel.OLMO3, "marin8b": BaseModel.MARIN8B}[match["base"]]
    runs = [Run(Text(match["text"]), int(match["dose"]), half, lr, seed, base) for half in Half]
    if runs[0].pair != pair:
        raise ValueError(f"{pair!r} is not canonical; use {runs[0].pair!r}")
    return runs
