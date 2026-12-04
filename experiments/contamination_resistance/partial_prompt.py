# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Partial-prompt completion check for benchmark memorization (Wu et al. 2025, arXiv:2507.10532).

The model sees the first :data:`PREFIX_RATIO` of a question's words as raw text (no chat template)
and continues it greedily. A model that saw the question in training reproduces the rest. Per item:

- ``exact``: the continuation's first ``n`` words equal the remainder's ``n`` words (lowercased,
  punctuation stripped from word edges);
- ``rouge_l``: ROUGE-L F1 on words between the continuation cut to ``n`` words and the remainder.

The prefix ends at a word boundary of the original text, so the prompt is a verbatim prefix.
"""

import re
from concurrent.futures import ThreadPoolExecutor

from experiments.contamination_resistance.sampling import completion_request

PREFIX_RATIO = 0.6
MAX_NEW_TOKENS = 256
_WORD = re.compile(r"\S+")
_EDGE = re.compile(r"^\W+|\W+$")


def split_question(question: str, ratio: float = PREFIX_RATIO) -> tuple[str, str]:
    """``(prefix, remainder)``: the text up to the end of word ``floor(ratio * n)``, and the rest."""
    words = list(_WORD.finditer(question))
    cut = int(ratio * len(words))
    if cut == 0 or cut == len(words):
        raise ValueError(f"cannot split a {len(words)}-word question at {ratio}")
    end = words[cut - 1].end()
    return question[:end], question[end:]


def normalized_words(text: str) -> list[str]:
    return [w for w in (_EDGE.sub("", m.group(0)).lower() for m in _WORD.finditer(text)) if w]


def lcs_length(a: list[str], b: list[str]) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l(candidate: list[str], reference: list[str]) -> float:
    if not candidate or not reference:
        return 0.0
    lcs = lcs_length(candidate, reference)
    if lcs == 0:
        return 0.0
    precision, recall = lcs / len(candidate), lcs / len(reference)
    return 2 * precision * recall / (precision + recall)


def score(continuation: str, remainder: str) -> dict:
    reference = normalized_words(remainder)
    candidate = normalized_words(continuation)[: len(reference)]
    return {"exact": candidate == reference, "rouge_l": rouge_l(candidate, reference), "num_words": len(reference)}


def complete_all(endpoint, rows: list[dict], concurrent_requests: int) -> list[dict]:
    """Greedy raw-text continuations of every row's question prefix, scored against its remainder."""

    def one(row: dict) -> dict:
        prefix, remainder = split_question(row["question"])
        payload = {
            "model": endpoint.model,
            "prompt": prefix,
            "n": 1,
            "temperature": 0.0,
            "max_tokens": MAX_NEW_TOKENS,
        }
        text = completion_request(endpoint.base_url, payload)["choices"][0]["text"]
        return {"id": row["id"], "prefix": prefix, "remainder": remainder, "continuation": text} | score(text, remainder)

    with ThreadPoolExecutor(max_workers=concurrent_requests) as pool:
        return list(pool.map(one, rows))
