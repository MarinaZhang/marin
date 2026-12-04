# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fidelity, contamination resistance, and leakage from per-item sample accuracies.

Every input is a vector of per-item accuracies ``p[i] in [0, 1]`` (fraction of the k sampled
rollouts graded correct), aligned on item id. Three model versions appear:

- clean: the base model, never trained on the benchmark;
- contaminated: the base model trained on the original test items;
- control: the same procedure and budget on an equal number of non-test items.

Binary metrics follow Sun et al. (2025): an item counts as solved when ``p >= threshold``, and a
metric is the fraction of items whose solved/unsolved status agrees between two conditions. The
soft metrics replace status agreement with ``1 - |p_a - p_b|``; they use every rollout and have
lower variance, so they are the default reward signal for optimizing rewrites.

Leakage is the benchmark-level summary: the share of the contamination gain on the original
benchmark that survives on the rewrite, ``gap(B') / gap(B)`` with
``gap = mean(p_contaminated) - mean(p_control)``. Resistance at benchmark level is ``1 - leakage``.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

SOLVED_THRESHOLD = 0.5


def solved(p: np.ndarray, threshold: float = SOLVED_THRESHOLD) -> np.ndarray:
    return p >= threshold


def binary_agreement(p_a: np.ndarray, p_b: np.ndarray, threshold: float = SOLVED_THRESHOLD) -> float:
    return float(np.mean(solved(p_a, threshold) == solved(p_b, threshold)))


def soft_agreement(p_a: np.ndarray, p_b: np.ndarray) -> float:
    return float(1.0 - np.mean(np.abs(p_a - p_b)))


def fidelity(p_clean_original: np.ndarray, p_clean_rewrite: np.ndarray, soft: bool = False) -> float:
    """Does the rewrite leave the clean model's per-item behavior unchanged?"""
    if soft:
        return soft_agreement(p_clean_original, p_clean_rewrite)
    return binary_agreement(p_clean_original, p_clean_rewrite)


def resistance(p_contaminated_rewrite: np.ndarray, p_control_rewrite: np.ndarray, soft: bool = False) -> float:
    """On the rewrite, does the contaminated model behave like the control model?"""
    if soft:
        return soft_agreement(p_contaminated_rewrite, p_control_rewrite)
    return binary_agreement(p_contaminated_rewrite, p_control_rewrite)


def contamination_gap(p_contaminated: np.ndarray, p_control: np.ndarray) -> float:
    return float(np.mean(p_contaminated - p_control))


def leakage(
    p_contaminated_original: np.ndarray,
    p_control_original: np.ndarray,
    p_contaminated_rewrite: np.ndarray,
    p_control_rewrite: np.ndarray,
) -> float:
    """Fraction of the original contamination gap that survives the rewrite (0 = fully removed)."""
    gap_original = contamination_gap(p_contaminated_original, p_control_original)
    if gap_original <= 0:
        raise ValueError(f"contamination produced no gain on the original benchmark (gap {gap_original:.4f})")
    return contamination_gap(p_contaminated_rewrite, p_control_rewrite) / gap_original


def sensitive_items(
    p_contaminated_original: np.ndarray, p_control_original: np.ndarray, threshold: float = SOLVED_THRESHOLD
) -> np.ndarray:
    """Mask of items whose solved status contamination flipped on the original benchmark.

    Binary resistance of the identity "rewrite" equals the fraction of items outside this mask, so
    resistance restricted to the mask is the part of the metric a rewrite can actually move.
    """
    return solved(p_contaminated_original, threshold) != solved(p_control_original, threshold)


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float


def bootstrap(
    statistic: Callable[..., float], arrays: tuple[np.ndarray, ...], num_resamples: int, seed: int
) -> Interval:
    """Percentile 95% interval from resampling items (rows shared across all arrays)."""
    n = len(arrays[0])
    if any(len(a) != n for a in arrays):
        raise ValueError("bootstrap arrays must be item-aligned")
    rng = np.random.default_rng(seed)
    draws = np.empty(num_resamples)
    for b in range(num_resamples):
        idx = rng.integers(0, n, size=n)
        draws[b] = statistic(*(a[idx] for a in arrays))
    low, high = np.percentile(draws, [2.5, 97.5])
    return Interval(statistic(*arrays), float(low), float(high))
