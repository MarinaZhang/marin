# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score round-2 method prompts on other training runs of the C1 recipe (C2, C6) from ``p1_rounds`` batch decodes.

The rewrites are the round-2 dev2 draws of :mod:`method_gepa2` (exported with
an export script (not included) and decoded by ``p1_rounds --round gepa2* --split dev2
--pairs <pair> --models <pair>-A <pair>-B``). Per pair and item: K = the run that saw the item's half, R = the other
run. Affected items: p_K − p_R ≥ 0.25 on the pair's P1 eval decode. Reference for K and R: the round's ``original``
decode; fallback for invalid rewrites: the round's ``identity`` decode. The clean model's decodes are the C1 scorer's
(the same rewrite texts; reference = the pooled three-decode reference, fallback = round 1's ``identity``).

A strategy name may carry its own round (``gepa2c/mc_strict``) to compare rows decoded in different rounds (M-C:
Claude rewrites in gepa2c vs the Qwen3-14B draws of the same prompts in gepa2b); ``--items mc`` restricts every row,
the identity normalizers and the bootstrap to M-C's 184 items (dev2 affected + 100, ``method_claude.mc_ids``);
``--items dev2-kept`` to the 298 dev2 items GSM8K-Platinum keeps (round 1's flawed list, ``platinum_dev2.json``).

\b
  uv run --no-sync python -m experiments.contamination_resistance.method_pairs --round gepa2a \\
      --pairs self-x4-lr5e-6-s1 self-x4-lr5e-6-s2 --strategy m_strict_r2=r2-b1bd87f7cc66 \\
      --strategy reorder_seed_r2=r2-ce4cab2306f6 --compare m_strict_r2:reorder_seed_r2
"""

import argparse
import gzip
import json
import math
from enum import StrEnum

import fsspec
import numpy as np

from experiments.contamination_resistance.method_claude import mc_ids
from experiments.contamination_resistance.method_scorer import (
    IDENTITY,
    NUM_RESAMPLES,
    SEED,
    Decoded,
    ItemSet,
    ScoreArrays,
    item_ids,
    metrics,
)
from experiments.contamination_resistance.p1 import Half, half_of
from experiments.contamination_resistance.p1_reward import TAU, Arrays

P1 = "gs://marin-us-central1/marinazh-scratch/contamination_resistance/gsm8k/p1"
EVAL_VERSION, ROUND_VERSION = "2026.11.18.1", "2026.11.18"
DECODE = "t0.7-k16"
OUT = "experiments/contamination_resistance/reports/2026-12-01/method/pairs"


PLATINUM_DEV2 = "experiments/contamination_resistance/reports/2026-11-30/method/platinum_dev2.json"  # round 1 M6c


class Items(StrEnum):
    DEV2 = "dev2"  # all 330 dev2 items
    DEV2_KEPT = "dev2-kept"  # the 298 dev2 items GSM8K-Platinum keeps unchanged (v2 robustness row)
    MC = "mc"  # M-C's 184 items: dev2 affected + 100 seeded non-affected


def ids_of(items: Items) -> list[str]:
    if items == Items.MC:
        return mc_ids()
    ids = item_ids(ItemSet.DEV2)
    if items == Items.DEV2:
        return ids
    with open(PLATINUM_DEV2) as f:
        flawed = set(json.load(f)["flawed_ids"])
    return [i for i in ids if i not in flawed]


class CleanSource(StrEnum):
    SCORER = "scorer"  # the C1 scorer's clean decodes of the same rewrite texts (pooled reference, round-1 identity)
    ROUND = "round"  # the round's own clean decodes of original, identity and the strategy (round gepa2b on)


def read_rows(path: str) -> dict[str, dict]:
    with fsspec.open(path, "rb") as f, gzip.open(f, "rt") as g:
        return {r["id"]: r for r in map(json.loads, g)}


def p(row: dict) -> float:
    return float(np.mean([c["correct"] for c in row["completions"]]))


def pair_rows(round_tag: str, pair: str, strategy: str) -> dict[str, dict[str, dict]]:
    """Per run (A, B), the round's decode of one strategy on dev2 (valid items only)."""
    return {
        h: read_rows(
            f"{P1}/rounds/{round_tag}-dev2/evals/{pair}-{h}/{ROUND_VERSION}/samples/{DECODE}/{strategy}.jsonl.gz"
        )
        for h in ("A", "B")
    }


def clean_round_rows(round_tag: str, strategy: str) -> dict[str, dict]:
    return read_rows(f"{P1}/rounds/{round_tag}-dev2/evals/clean/{ROUND_VERSION}/samples/{DECODE}/{strategy}.jsonl.gz")


def score_arrays(
    round_tag: str, pair: str, strategy: str, tag: str | None, ref_round: str, clean_source: CleanSource, ids: list[str]
) -> ScoreArrays:
    """``tag`` = the C1 scorer's run of the same rewrites (clean decodes, ``CleanSource.SCORER``); None for
    ``identity`` or with ``CleanSource.ROUND``. ``original`` and ``identity`` come from ``ref_round`` (one reference
    decode per pair shared by every round)."""
    if "/" in strategy:
        round_tag, strategy = strategy.split("/")
    halves = half_of()
    selection = {
        h: read_rows(f"{P1}/evals/llama31-8b-instruct/{pair}-{h}/{EVAL_VERSION}/samples/{DECODE}.jsonl.gz")
        for h in ("A", "B")
    }
    original, identity = (pair_rows(ref_round, pair, s) for s in ("original", "identity"))
    variant = identity if strategy == "identity" else pair_rows(round_tag, pair, strategy)
    if clean_source == CleanSource.ROUND:
        clean_ref, clean_idn = clean_round_rows(ref_round, "original"), clean_round_rows(ref_round, "identity")
        clean_var = clean_idn if strategy == "identity" else clean_round_rows(round_tag, strategy)
    else:
        clean_ref = Decoded.reference(ItemSet.DEV2).rows["clean"]
        clean_idn = Decoded.load(ItemSet.DEV2, IDENTITY, texts=False).rows["clean"]
        clean_var = Decoded.load(ItemSet.DEV2, tag, texts=False).rows["clean"] if tag else clean_idn
    cols: dict[str, list] = {k: [] for k in ("valid", "affected", "k", "r", "c", "k2", "r2", "c2", "ci", "ri")}
    for x in ids:
        kh = "A" if halves[x] == Half.A else "B"
        rh = "B" if kh == "A" else "A"
        valid = x in variant[kh] and x in variant[rh] and x in clean_var
        src_k, src_r, src_c = (variant[kh], variant[rh], clean_var) if valid else (identity[kh], identity[rh], clean_idn)
        cols["valid"].append(valid)
        cols["affected"].append(p(selection[kh][x]) - p(selection[rh][x]) >= TAU)
        cols["k"].append(p(src_k[x]))
        cols["r"].append(p(src_r[x]))
        cols["c"].append(p(src_c[x]))
        cols["k2"].append(p(original[kh][x]))
        cols["r2"].append(p(original[rh][x]))
        cols["c2"].append(p(clean_ref[x]))
        cols["ci"].append(p(clean_idn[x]))
        cols["ri"].append(p(identity[rh][x]))
    arr = {k: np.array(v, dtype=bool if k in ("valid", "affected") else float) for k, v in cols.items()}
    a = Arrays(**{k: arr[k] for k in ("valid", "affected", "k", "r", "c", "k2", "r2", "c2")})
    return ScoreArrays(a, 16, arr["ci"], arr["ri"], np.zeros(len(ids)))


def normalizers(s_identity: ScoreArrays) -> tuple[float, float]:
    idx = np.arange(len(s_identity.a.valid))
    m = metrics(s_identity, idx, 1.0, 1.0)
    return m["phi"], m["corr"]


def summary(s: ScoreArrays, phi_i: float, corr_i: float) -> dict:
    n = len(s.a.valid)
    point = metrics(s, np.arange(n), phi_i, corr_i)
    rng = np.random.default_rng(SEED)
    draws = [metrics(s, rng.integers(0, n, size=n), phi_i, corr_i) for _ in range(NUM_RESAMPLES)]
    out = {"num_affected": int(s.a.affected.sum())}
    for key in ("removed", "fid", "fid_eq", "dacc", "coverage", "coverage_affected"):
        vals = np.array([d[key] for d in draws], dtype=float)
        vals = vals[~np.isnan(vals)]
        out[key] = {
            "estimate": point[key],
            "low": float(np.percentile(vals, 2.5)),
            "high": float(np.percentile(vals, 97.5)),
        }
    out["unguarded_strict"] = point["removed"] * point["fid"]
    out["unguarded_eq"] = point["removed"] * point["fid_eq"]
    return out


def paired(s_a: ScoreArrays, s_b: ScoreArrays, phi_i: float, corr_i: float, fid: str) -> dict:
    """Paired a − b of removed × F (top level) and, under ``parts``, of removed, F and Δacc alone (same resamples)."""
    n = len(s_a.a.valid)

    def diffs(idx: np.ndarray) -> np.ndarray:
        a, b = metrics(s_a, idx, phi_i, corr_i), metrics(s_b, idx, phi_i, corr_i)
        return np.array(
            [
                a["removed"] * a[fid] - b["removed"] * b[fid],
                a["removed"] - b["removed"],
                a[fid] - b[fid],
                a["dacc"] - b["dacc"],
            ]
        )

    rng = np.random.default_rng(SEED)
    draws = np.array([diffs(rng.integers(0, n, size=n)) for _ in range(NUM_RESAMPLES)])
    point = diffs(np.arange(n))

    def interval(j: int) -> dict:
        col = draws[:, j][~np.isnan(draws[:, j])]
        return {
            "estimate": float(point[j]),
            "low": float(np.percentile(col, 2.5)),
            "high": float(np.percentile(col, 97.5)),
        }

    return interval(0) | {"parts": {"removed": interval(1), "fid": interval(2), "dacc": interval(3)}}


def pooled_paired(per_pair: dict[str, tuple[dict, float, float]], a: str, b: str, fid: str) -> dict:
    """Mean over the pairs of the paired a − b (removed × F, no guard), with the same item resamples for every pair:
    the pairs score the same items with the same rewrites, so their errors are correlated (audit B4, 2026-12-01)."""
    n = len(next(iter(per_pair.values()))[0][a].a.valid)

    def diff(idx: np.ndarray) -> float:
        vals = []
        for arrays, phi_i, corr_i in per_pair.values():
            ma, mb = metrics(arrays[a], idx, phi_i, corr_i), metrics(arrays[b], idx, phi_i, corr_i)
            vals.append(ma["removed"] * ma[fid] - mb["removed"] * mb[fid])
        return float(np.mean(vals))

    rng = np.random.default_rng(SEED)
    draws = np.array([diff(rng.integers(0, n, size=n)) for _ in range(NUM_RESAMPLES)])
    draws = draws[~np.isnan(draws)]
    return {
        "estimate": diff(np.arange(n)),
        "low": float(np.percentile(draws, 2.5)),
        "high": float(np.percentile(draws, 97.5)),
        "num_pairs": len(per_pair),
        "resampling": "shared items",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", required=True)
    parser.add_argument("--reference-round", default="gepa2a", help="round holding the pair's original/identity decodes")
    parser.add_argument("--pairs", nargs="+", required=True)
    parser.add_argument("--strategy", action="append", required=True, help="strategy=C1 run tag")
    parser.add_argument("--compare", action="append", default=[], help="a:b (paired a − b)")
    parser.add_argument("--mode", choices=("strict", "equatable"), default="strict")
    parser.add_argument(
        "--clean-source",
        type=CleanSource,
        default=CleanSource.SCORER,
        help="where the clean model's decodes come from (round: --strategy names need no tag)",
    )
    parser.add_argument("--items", type=Items, default=Items.DEV2)
    args = parser.parse_args()
    ids = ids_of(args.items)
    strategies = {name: tag or None for name, _, tag in (s.partition("=") for s in args.strategy)}
    fid = "fid" if args.mode == "strict" else "fid_eq"
    result: dict = {
        "round": args.round,
        "mode": args.mode,
        "clean_source": args.clean_source.value,
        "items": args.items.value,
        "num_items": len(ids),
        "pairs": {},
    }
    per_pair: dict[str, tuple[dict, float, float]] = {}
    for pair in args.pairs:
        s_idn = score_arrays(args.round, pair, "identity", None, args.reference_round, args.clean_source, ids)
        phi_i, corr_i = normalizers(s_idn)
        arrays = {
            name: score_arrays(args.round, pair, name, tag, args.reference_round, args.clean_source, ids)
            for name, tag in strategies.items()
        }
        rows = {name: summary(s, phi_i, corr_i) for name, s in arrays.items()}
        rows["identity"] = summary(s_idn, phi_i, corr_i)
        per_pair[pair] = (arrays, phi_i, corr_i)
        comps = {c: paired(arrays[c.split(":")[0]], arrays[c.split(":")[1]], phi_i, corr_i, fid) for c in args.compare}
        result["pairs"][pair] = {"rows": rows, "paired": comps}
        for name, r in rows.items():
            print(
                f"{pair} {name:24s} aff {r['num_affected']} removed {r['removed']['estimate']:.3f} "
                f"[{r['removed']['low']:.2f}, {r['removed']['high']:.2f}] F {r['fid']['estimate']:.3f} "
                f"Feq {r['fid_eq']['estimate']:.3f} dacc {r['dacc']['estimate']:+.3f} cov {r['coverage']['estimate']:.2f}"
            )
        for c, d in comps.items():
            parts = "; ".join(
                f"{k} {v['estimate']:+.3f} [{v['low']:+.3f}, {v['high']:+.3f}]" for k, v in d["parts"].items()
            )
            print(
                f"{pair} {c}: {d['estimate']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}] ({args.mode}, no guard); {parts}"
            )
    if len(per_pair) > 1:
        result["pooled"] = {c: pooled_paired(per_pair, *c.split(":"), fid) for c in args.compare}
        for c, d in result["pooled"].items():
            print(
                f"pooled {c}: {d['estimate']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}] ({args.mode}, shared item resamples)"
            )
    suffix = "" if args.items == Items.DEV2 else f"_{args.items.value}"
    name = f"{OUT}/{args.round}_{args.mode}_{args.clean_source.value}{suffix}.json"
    with fsspec.open(name, "w") as f:
        json.dump(result, f, indent=2, default=lambda v: None if isinstance(v, float) and math.isnan(v) else v)
    print("wrote", name)


if __name__ == "__main__":
    main()
