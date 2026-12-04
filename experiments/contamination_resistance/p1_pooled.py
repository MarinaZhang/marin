# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pool rewrite scores over several training runs of one recipe (round-2 plan A0: C1, C2, C6 on GSM8K held-out).

Each pair is scored exactly as :mod:`p1_reward` scores it (same item arrays, identity fallback, affected items,
phi(identity) and equatable correlation per pair). The pooled estimate of a metric is the mean of the pairs' point
estimates. Its 95% interval is a two-stage bootstrap: per resample, draw the pairs with replacement and the items
with replacement (one item draw shared by every drawn pair, since all pairs score the same items), then average
the drawn pairs' metrics on those items. Item draws use ``p1_reward``'s generator and seed, and the pair draws a
separate generator, so with a single pair every interval equals ``p1_reward``'s (the reproduction check).

\b
  uv run --no-sync python -m experiments.contamination_resistance.p1_pooled --split heldout \\
    --pairs self-x4-lr5e-6 self-x4-lr5e-6-s1 self-x4-lr5e-6-s2 --strategies b0-heldout:identity ... \\
    --compare f1-heldout:m_strict b0-heldout:itd --out reports/2026-12-01/gsm8k/a0_pooled_heldout
"""

import argparse
import json
import logging
import math
import os
from dataclasses import dataclass

import numpy as np

from experiments.contamination_resistance.p1_reward import (
    MAX_DACC,
    MAX_DACC_EQUATABLE,
    NUM_RESAMPLES,
    SEED,
    Arrays,
    Pair,
    item_correlation,
    load_strategy,
    p1_eval_rows,
    point_metrics,
    read_items,
    strategy_arrays,
    subset_ids,
)
from experiments.contamination_resistance.splits import Split, split_item_ids

logger = logging.getLogger(__name__)

PAIR_SEED = SEED + 1  # pair draws; the item draws reuse p1_reward's SEED
KEYS = (
    "coverage",
    "coverage_affected",
    "num_affected",
    "removed",
    "removed_all",
    "fid",
    "dacc",
    "score",
    "fid_eq",
    "score_eq",
)
DIFF_KEYS = ("removed", "fid", "score", "score_eq")


@dataclass(frozen=True)
class PairArrays:
    """One pair's item arrays per strategy, with the normalizers p1_reward uses for that pair."""

    pair: str
    num_affected: int
    phi_identity: float
    corr_identity: float
    arrays: dict[str, Arrays]

    def metrics(self, spec: str, idx: np.ndarray) -> dict:
        a = self.arrays[spec]
        m = point_metrics(a, idx, self.phi_identity)
        fid_eq = min(item_correlation(a, idx) / self.corr_identity, 1.0)
        return {k: m[k] for k in KEYS if k in m} | {"fid_eq": fid_eq, "score_eq": m["removed"] * fid_eq}


def load_pair(name: str, split: Split, specs: list[str], items: frozenset[str] | None = None) -> PairArrays:
    """Arrays of every strategy of one pair (on ``items`` only, when given; identity's normalizers and the affected
    set are then taken on that subset); rows are dropped after each strategy to bound memory."""
    pair = Pair.parse(name)
    item_ids = subset_ids(split_item_ids(split), items)
    tag_b0 = f"b0-{split.value}"
    selection = {m: p1_eval_rows(m, pair.base) for m in pair.models}
    reference = load_strategy(f"{tag_b0}:original", pair.models, pair.base)
    fallback = load_strategy(f"{tag_b0}:identity", pair.models, pair.base)
    identity = strategy_arrays(pair, item_ids, fallback, reference, fallback, selection)
    every = np.arange(len(item_ids))
    phi_identity = point_metrics(identity, every, None)["phi"]
    corr_identity = item_correlation(identity, every)
    arrays = {}
    for spec in specs:
        arrays[spec] = strategy_arrays(
            pair, item_ids, load_strategy(spec, pair.models, pair.base), reference, fallback, selection
        )
        logger.info("%s: loaded %s", name, spec)
    return PairArrays(name, int(identity.affected.sum()), phi_identity, corr_identity, arrays)


def interval(values: list[float]) -> tuple[float, float]:
    v = np.array(values, dtype=float)
    v = v[~np.isnan(v)]
    if not len(v):
        return math.nan, math.nan
    low, high = np.percentile(v, [2.5, 97.5])
    return float(low), float(high)


def pooled(pairs: list[PairArrays], statistic) -> dict:
    """``statistic(pair, idx) -> dict of floats``, averaged over pairs, with the two-stage bootstrap interval."""
    n = len(next(iter(pairs[0].arrays.values())).valid)
    every = np.arange(n)
    per_pair = [statistic(p, every) for p in pairs]
    keys = per_pair[0].keys()
    estimate = {k: float(np.mean([m[k] for m in per_pair])) for k in keys}
    item_rng = np.random.default_rng(SEED)
    pair_rng = np.random.default_rng(PAIR_SEED)
    draws: dict[str, list[float]] = {k: [] for k in keys}
    for _ in range(NUM_RESAMPLES):
        drawn = pair_rng.integers(0, len(pairs), size=len(pairs)) if len(pairs) > 1 else np.zeros(1, dtype=int)
        idx = item_rng.integers(0, n, size=n)
        cache: dict[int, dict] = {}
        for j in set(drawn.tolist()):
            cache[j] = statistic(pairs[j], idx)
        for k in keys:
            draws[k].append(float(np.mean([cache[j][k] for j in drawn])))
    out = {}
    for k in keys:
        low, high = interval(draws[k])
        out[k] = {"estimate": estimate[k], "low": low, "high": high}
    out["per_pair"] = {p.pair: m for p, m in zip(pairs, per_pair, strict=True)}
    return out


def evaluate(pairs: list[PairArrays], specs: list[str], compare: list[tuple[str, str]]) -> dict:
    results = {
        "pairs": [p.pair for p in pairs],
        "num_affected": {p.pair: p.num_affected for p in pairs},
        "num_resamples": NUM_RESAMPLES,
        "strategies": {},
        "comparisons": {},
    }
    for spec in specs:
        m = pooled(pairs, lambda p, idx, spec=spec: p.metrics(spec, idx))
        m["guard_pass"] = abs(m["dacc"]["estimate"]) <= MAX_DACC
        m["guard_eq_pass"] = abs(m["dacc"]["estimate"]) <= MAX_DACC_EQUATABLE
        results["strategies"][spec] = m
        logger.info(
            "%s: removed %.3f [%.3f, %.3f]", spec, m["removed"]["estimate"], m["removed"]["low"], m["removed"]["high"]
        )
    for x, y in compare:

        def diff(p: PairArrays, idx: np.ndarray, x=x, y=y) -> dict:
            mx, my = p.metrics(x, idx), p.metrics(y, idx)
            return {k: mx[k] - my[k] for k in DIFF_KEYS}

        results["comparisons"][f"{x} - {y}"] = pooled(pairs, diff)
    return results


def fmt(ci: dict) -> str:
    return f"{ci['estimate']:.3f} [{ci['low']:.3f}, {ci['high']:.3f}]"


def markdown(results: dict, split: Split) -> str:
    names = results["pairs"]
    lines = [
        f"# Pooled reward v2 on {split.value}: {', '.join(names)} (mean of per-pair estimates; 95% two-stage "
        f"bootstrap over pairs and items, {results['num_resamples']} resamples)",
        "",
        "Affected items per pair: " + ", ".join(f"{p} {n}" for p, n in results["num_affected"].items()),
        "",
        "| strategy | gain removed (pooled) | per pair | F strict | Δacc | strict guard | removed × F | F eq | removed × F eq |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    order = sorted(results["strategies"].items(), key=lambda kv: -np.nan_to_num(kv[1]["removed"]["estimate"], nan=-9))
    for spec, m in order:
        per = " / ".join(f"{m['per_pair'][p]['removed']:.3f}" for p in names)
        lines.append(
            f"| {spec} | {fmt(m['removed'])} | {per} | {fmt(m['fid'])} | {m['dacc']['estimate']:+.3f} | "
            f"{'ok' if m['guard_pass'] else 'FAIL'} | {fmt(m['score'])} | {fmt(m['fid_eq'])} | {fmt(m['score_eq'])} |"
        )
    for name, d in results["comparisons"].items():
        per = " / ".join(f"{d['per_pair'][p]['removed']:+.3f}" for p in names)
        lines.append(
            f"\n- {name}: removed {fmt(d['removed'])} (per pair {per}); removed × F {fmt(d['score'])}; "
            f"F {fmt(d['fid'])}; removed × F eq {fmt(d['score_eq'])}"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", nargs="+", required=True)
    parser.add_argument("--split", type=Split, choices=tuple(Split), required=True)
    parser.add_argument("--strategies", nargs="+", required=True, help="tag:name, tag:a|tag:b, or with a !mask")
    parser.add_argument("--compare", nargs=2, action="append", default=[], metavar=("A", "B"))
    parser.add_argument("--out", required=True, help="Output stem (writes .json and .md).")
    parser.add_argument("--items", default=None, help="JSON list of item ids: score on this subset of the split only.")
    args = parser.parse_args()
    items = read_items(args.items)
    for x, y in args.compare:
        if x not in args.strategies or y not in args.strategies:
            raise ValueError(f"--compare {x} {y}: both must be listed in --strategies")
    pairs = [load_pair(name, args.split, args.strategies, items) for name in args.pairs]
    results = evaluate(pairs, args.strategies, [tuple(c) for c in args.compare])
    results["items"] = args.items
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(f"{args.out}.json", "w") as f:
        json.dump(results, f, indent=2)
    text = markdown(results, args.split)
    with open(f"{args.out}.md", "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
