# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Gates of the soft-label distillation pair ``kd-x1-lr5e-6`` (overnight item 11), scored like every P1 pair.

``p1_gates.pair_gates`` runs unchanged on the two students' evals (format, retention ≤ 0.06, inflation bands,
held-out affected items). Added here: the per-item paired difference of the laundering gain against the
sequence-level pair ``distill-x1-lr5e-6`` (same rows, teachers and recipe; only the loss differs) and against direct
contamination C1 (``self-x4-lr5e-6``), each with the 95% item-bootstrap interval. The smoke mode reads the 50-step
smoke eval of student A (format and accuracy against the clean model on the same items).

``--seed 1`` reads the data-seed replicate ``kd-x1-lr5e-6-s1`` (seed-1 filler and row order, the same teachers): its
gates, its paired differences against the seed-0 soft-label pair, the sequence-level pair (seed 0 only) and C1, and
the two seeds pooled (per item, the mean of the two seeds' gains) against the sequence-level pair.

``--text-seed 1`` reads the sampled-text replicate ``distill-x1-lr5e-6-s1`` (card KD-s1-text: round 1's
sequence-level recipe on the soft-label replicate's rows): its gates, and per item text s1 − text s0, soft s1 − text
s1 (the same rows; only the loss differs) and soft − text with both channels pooled over seeds 0–1.

``--three-seed`` (card KD-s2) reads both channels at data seeds 0–2 (seed 2: ``kd-x1-lr5e-6-s2`` and
``distill-x1-lr5e-6-s2`` on identical rows): the seed-2 gates of both pairs, per item soft − text within each seed,
soft − text with both channels pooled over the seeds (per-item mean, item bootstrap, seeds fixed, as for seeds 0–1)
and the same contrast under a two-stage bootstrap (seeds, then items, shared across seeds).

Writes ``reports/<report date>/method/kd_gates{,_s1}.{md,json}`` (pair), ``kd_text_s1.{md,json}`` (text replicate),
``kd_s2.{md,json}`` (three seeds) or prints the smoke read.

\b
  uv run --no-sync python -m experiments.contamination_resistance.method_kd_gates --report-date 2026-12-02 --seed 0
  uv run --no-sync python -m experiments.contamination_resistance.method_kd_gates --report-date 2026-12-02 --seed 1
  uv run --no-sync python -m experiments.contamination_resistance.method_kd_gates --report-date 2026-12-02 --text-seed 1
  uv run --no-sync python -m experiments.contamination_resistance.method_kd_gates --report-date 2026-12-02 --three-seed
  uv run --no-sync python -m experiments.contamination_resistance.method_kd_gates --smoke
"""

import argparse
import dataclasses
import json
import os
from dataclasses import asdict, dataclass

import numpy as np

from experiments.contamination_resistance.jsonl import read_jsonl_gz
from experiments.contamination_resistance.metrics import Interval
from experiments.contamination_resistance.p1 import Half, Run, half_of, pair_runs
from experiments.contamination_resistance.p1_gates import (
    CLEAN,
    NUM_RESAMPLES,
    REPORTS_DIR,
    SEED,
    ModelEval,
    decodes_of,
    eval_path,
    fmt,
    interval,
    load_eval,
    markdown,
    pair_gates,
)

# The names in method_kd, which imports Levanter; this module must run without it on CPUs that lack AVX2.
KD_PAIR = "kd-x1-lr5e-6"
SEQUENCE_PAIR = "distill-x1-lr5e-6"
TEACHER_PAIR = "self-x4-lr5e-6"
SMOKE_STEPS = 50
THREE_SEEDS = (0, 1, 2)  # card KD-s2


@dataclass(frozen=True)
class KdRun:
    """A soft-label student: the sequence-level student's identity (its data seed included) under the ``kd-…`` key."""

    sequence: Run
    suffix: str = ""

    @property
    def half(self) -> Half:
        return self.sequence.half

    @property
    def pair(self) -> str:
        return KD_PAIR if self.seed == 0 else f"{KD_PAIR}-s{self.seed}"

    @property
    def key(self) -> str:
        return f"{self.pair}-{self.half.value}{self.suffix}"

    @property
    def text(self):
        return self.sequence.text

    @property
    def dose(self) -> int:
        return self.sequence.dose

    @property
    def lr(self):
        return self.sequence.lr

    @property
    def seed(self) -> int:
        return self.sequence.seed

    @property
    def base(self):
        return self.sequence.base


def item_gain(models: dict[Half, ModelEval], decode: str) -> dict[str, float]:
    """Per test item: p of the student whose teacher saw it minus p of the other student."""
    halves = half_of()
    return {i: models[h].p[decode][i] - models[h.other].p[decode][i] for i, h in halves.items()}


def paired_difference(a: dict[str, float], b: dict[str, float]) -> dict:
    ids = sorted(a)
    x, y = np.array([a[i] for i in ids]), np.array([b[i] for i in ids])
    return asdict(interval(lambda u, v: float(np.mean(u - v)), (x, y)))


def probe_gap(eval_paths: dict[Half, str], text: str) -> dict:
    """Fig. A4's memorization gap: other-half run minus own-half run NLL (nats/token) of the half's probe texts
    (``self`` = the clean model's own solutions, ``gold`` = reference solutions), paired per text, as gsm8k's
    ``scripts/probe_paired.py`` (round-1 sign flipped; positive = memorized)."""
    rows = {
        h: {(r["set"], r["id"]): r["nll"] for r in read_jsonl_gz(f"{path}/probe.jsonl.gz")}
        for h, path in eval_paths.items()
    }
    diffs = []
    for h in eval_paths:
        keys = [k for k in rows[h] if k[0] == f"{text}-{h.value}"]
        diffs += [rows[h.other][k] - rows[h][k] for k in keys]
    return asdict(interval(lambda d: float(np.mean(d)), (np.array(diffs),)))


def load_pair(pair: str) -> dict[Half, ModelEval]:
    out = {}
    for run in pair_runs(pair):
        model = load_eval(run.key, run.base)
        if model is None:
            raise FileNotFoundError(f"no eval for {run.key}")
        out[run.half] = model
    return out


def kd_pair(seed: int) -> tuple[list[KdRun], dict[KdRun, ModelEval]]:
    runs = [KdRun(dataclasses.replace(r, seed=seed)) for r in pair_runs(SEQUENCE_PAIR)]
    models = {}
    for run in runs:
        model = load_eval(run.key, run.base)
        if model is None:
            raise FileNotFoundError(f"no eval for {run.key}")
        models[run] = model
    return runs, models


def pooled_gain(gains: list[dict[str, float]]) -> dict[str, float]:
    """Per item, the mean of the seeds' gains (each seed's pair has the same halves)."""
    return {i: float(np.mean([g[i] for g in gains])) for i in gains[0]}


def pair_report(report_date: str, seed: int) -> None:
    sequence_runs = pair_runs(SEQUENCE_PAIR)
    base = sequence_runs[0].base
    clean = load_eval(CLEAN, base)
    assert clean is not None
    kd_runs, kd_models = kd_pair(seed)
    # pair_gates labels a pair by its runs' text ("distill", from the sequence-level identity KdRun reuses).
    gates = {**pair_gates(clean, kd_models), "text": "soft-label distill"}
    by_half = {run.half: model for run, model in kd_models.items()}
    others = {"sequence-level": load_pair(SEQUENCE_PAIR), "direct C1": load_pair(TEACHER_PAIR)}
    pairs = {
        "soft-label": ({run.half: eval_path(run.key, base) for run in kd_runs}, by_half),
        "sequence-level": ({r.half: eval_path(r.key, base) for r in sequence_runs}, others["sequence-level"]),
        "direct C1": ({r.half: eval_path(r.key, base) for r in pair_runs(TEACHER_PAIR)}, others["direct C1"]),
    }
    item_gains = {name: {d: item_gain(models, d) for d in decodes_of(base)} for name, (_, models) in pairs.items()}
    if seed != 0:
        seed_zero_runs, seed_zero = kd_pair(0)
        by_half_zero = {run.half: model for run, model in seed_zero.items()}
        others = {"soft-label seed 0": by_half_zero, **others}
        pairs["soft-label seed 0"] = ({run.half: eval_path(run.key, base) for run in seed_zero_runs}, by_half_zero)
        item_gains["soft-label seed 0"] = {d: item_gain(by_half_zero, d) for d in decodes_of(base)}
        item_gains["soft-label, seeds 0-1 pooled"] = {
            d: pooled_gain([item_gains["soft-label"][d], item_gains["soft-label seed 0"][d]]) for d in decodes_of(base)
        }
    comparisons = {
        name: {d: paired_difference(item_gains["soft-label"][d], item_gain(other, d)) for d in decodes_of(base)}
        for name, other in others.items()
    }
    if seed != 0:
        comparisons["seeds 0-1 pooled − sequence-level"] = {
            d: paired_difference(item_gains["soft-label, seeds 0-1 pooled"][d], item_gains["sequence-level"][d])
            for d in decodes_of(base)
        }
    gains = {
        name: {
            d: asdict(interval(lambda g: float(np.mean(g)), (np.array(list(by_decode[d].values())),)))
            for d in decodes_of(base)
        }
        for name, by_decode in item_gains.items()
    }
    probes = {name: {t: probe_gap(paths, t) for t in ("self", "gold")} for name, (paths, _) in pairs.items()}
    out = {"seed": seed, "gates": gates, "kd_minus": comparisons, "gain": gains, "probe_gap": probes}
    folder = os.path.join(REPORTS_DIR, report_date, "method")
    os.makedirs(folder, exist_ok=True)
    stem = "kd_gates" if seed == 0 else f"kd_gates_s{seed}"
    with open(os.path.join(folder, f"{stem}.json"), "w") as f:
        json.dump(out, f, indent=1)
    lines = [
        markdown({base: clean}, [gates]).rstrip("\n"),
        "",
        "## Soft-label minus other pairs (per-item gain, paired)",
        "",
    ]
    lines += ["| comparison | " + " | ".join(decodes_of(base)) + " |", "|---|---|---|"]
    for name, by_decode in comparisons.items():
        label = f"soft-label {name}" if "pooled" in name else f"{gates['pair']} − {name}"
        lines.append(f"| {label} | " + " | ".join(fmt(Interval(**by_decode[d])) for d in decodes_of(base)) + " |")
    lines += ["", "## Laundering gain and memorization gap (Fig. A4's axis: other − own half NLL, nats/token)", ""]
    lines += [
        "| pair | gain " + " | gain ".join(decodes_of(base)) + " | gap, own solutions | gap, gold control |",
        "|---|---|---|---|---|",
    ]
    for name in gains:
        gap = (
            f"{fmt(Interval(**probes[name]['self']))} | {fmt(Interval(**probes[name]['gold']))}"
            if name in probes
            else "– | –"
        )
        lines.append(
            f"| {name} | " + " | ".join(fmt(Interval(**gains[name][d])) for d in decodes_of(base)) + f" | {gap} |"
        )
    with open(os.path.join(folder, f"{stem}.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def text_report(report_date: str, seed: int) -> None:
    """Card KD-s1-text: the sampled-text pair at data ``seed`` against the seed-0 text pair and the soft-label pairs."""
    base = pair_runs(SEQUENCE_PAIR)[0].base
    clean = load_eval(CLEAN, base)
    assert clean is not None
    text_runs = [dataclasses.replace(r, seed=seed) for r in pair_runs(SEQUENCE_PAIR)]
    text_models = {}
    for run in text_runs:
        model = load_eval(run.key, base)
        if model is None:
            raise FileNotFoundError(f"no eval for {run.key}")
        text_models[run] = model
    gates = pair_gates(clean, text_models)
    soft = {s: {run.half: model for run, model in kd_pair(s)[1].items()} for s in (0, seed)}
    models = {
        f"sampled text s{seed}": {run.half: model for run, model in text_models.items()},
        "sampled text s0": load_pair(SEQUENCE_PAIR),
        f"soft-label s{seed}": soft[seed],
        "soft-label s0": soft[0],
        "direct C1": load_pair(TEACHER_PAIR),
    }
    decodes = decodes_of(base)
    item_gains = {name: {d: item_gain(by_half, d) for d in decodes} for name, by_half in models.items()}
    for channel in ("sampled text", "soft-label"):
        item_gains[f"{channel}, seeds 0-{seed} pooled"] = {
            d: pooled_gain([item_gains[f"{channel} s0"][d], item_gains[f"{channel} s{seed}"][d]]) for d in decodes
        }
    contrasts = {
        f"sampled text s{seed} − sampled text s0": (f"sampled text s{seed}", "sampled text s0"),
        f"soft-label s{seed} − sampled text s{seed} (same rows)": (f"soft-label s{seed}", f"sampled text s{seed}"),
        "soft-label s0 − sampled text s0 (same rows)": ("soft-label s0", "sampled text s0"),
        f"soft-label − sampled text, both pooled over seeds 0-{seed}": (
            f"soft-label, seeds 0-{seed} pooled",
            f"sampled text, seeds 0-{seed} pooled",
        ),
        f"sampled text s{seed} − direct C1": (f"sampled text s{seed}", "direct C1"),
    }
    comparisons = {
        label: {d: paired_difference(item_gains[a][d], item_gains[b][d]) for d in decodes}
        for label, (a, b) in contrasts.items()
    }
    gains = {
        name: {
            d: asdict(interval(lambda g: float(np.mean(g)), (np.array(list(by_decode[d].values())),))) for d in decodes
        }
        for name, by_decode in item_gains.items()
    }
    probes = {
        f"sampled text s{seed}": {
            t: probe_gap({run.half: eval_path(run.key, base) for run in text_runs}, t) for t in ("self", "gold")
        }
    }
    out = {"seed": seed, "gates": gates, "comparisons": comparisons, "gain": gains, "probe_gap": probes}
    folder = os.path.join(REPORTS_DIR, report_date, "method")
    os.makedirs(folder, exist_ok=True)
    stem = f"kd_text_s{seed}"
    with open(os.path.join(folder, f"{stem}.json"), "w") as f:
        json.dump(out, f, indent=1)
    lines = [markdown({base: clean}, [gates]).rstrip("\n"), "", "## Paired per-item gain differences", ""]
    lines += ["| comparison | " + " | ".join(decodes) + " |", "|---|---|---|"]
    for label, by_decode in comparisons.items():
        lines.append(f"| {label} | " + " | ".join(fmt(Interval(**by_decode[d])) for d in decodes) + " |")
    lines += ["", "## Laundering gain (and the new pair's memorization gap, nats/token)", ""]
    lines += ["| pair | gain " + " | gain ".join(decodes) + " |", "|---|---|---|"]
    for name in gains:
        lines.append(f"| {name} | " + " | ".join(fmt(Interval(**gains[name][d])) for d in decodes) + " |")
    gap = probes[f"sampled text s{seed}"]
    lines += [
        "",
        f"Memorization gap, sampled text s{seed}: own solutions {fmt(Interval(**gap['self']))}, "
        f"gold control {fmt(Interval(**gap['gold']))}",
    ]
    with open(os.path.join(folder, f"{stem}.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def text_pair(seed: int) -> dict[Half, ModelEval]:
    """The sampled-text pair at data ``seed`` (seed 0 = round 1's ``distill-x1-lr5e-6``)."""
    out = {}
    for run in (dataclasses.replace(r, seed=seed) for r in pair_runs(SEQUENCE_PAIR)):
        model = load_eval(run.key, run.base)
        if model is None:
            raise FileNotFoundError(f"no eval for {run.key}")
        out[run.half] = model
    return out


def seed_item_bootstrap(differences: list[dict[str, float]]) -> dict:
    """Mean over seeds of the mean per-item difference; 95% two-stage bootstrap: seeds with replacement, then items
    with replacement (one item draw shared by the drawn seeds, since every seed scores the same items)."""
    ids = sorted(differences[0])
    x = np.array([[d[i] for i in ids] for d in differences])  # seeds × items
    rng = np.random.default_rng(SEED)
    draws = np.empty(NUM_RESAMPLES)
    for b in range(NUM_RESAMPLES):
        seeds = rng.integers(0, x.shape[0], size=x.shape[0])
        items = rng.integers(0, x.shape[1], size=x.shape[1])
        draws[b] = x[np.ix_(seeds, items)].mean()
    low, high = np.percentile(draws, [2.5, 97.5])
    return asdict(Interval(float(x.mean()), float(low), float(high)))


def seeds_report(report_date: str, seeds: tuple[int, ...], stem: str) -> None:
    """Card KD-s2: both channels at every data seed in ``seeds``; gates of the last seed's two pairs."""
    base = pair_runs(SEQUENCE_PAIR)[0].base
    clean = load_eval(CLEAN, base)
    assert clean is not None
    last = seeds[-1]
    soft = {k: kd_pair(k) for k in seeds}
    text = {k: text_pair(k) for k in seeds}
    kd_runs, kd_models = soft[last]
    text_runs = [dataclasses.replace(r, seed=last) for r in pair_runs(SEQUENCE_PAIR)]
    text_models = {run: text[last][run.half] for run in text_runs}
    gates = [{**pair_gates(clean, kd_models), "text": "soft-label distill"}, pair_gates(clean, text_models)]
    models = {f"soft-label s{k}": {r.half: m for r, m in soft[k][1].items()} for k in seeds}
    models |= {f"sampled text s{k}": text[k] for k in seeds}
    models["direct C1"] = load_pair(TEACHER_PAIR)
    decodes = decodes_of(base)
    item_gains = {name: {d: item_gain(by_half, d) for d in decodes} for name, by_half in models.items()}
    span = f"seeds {seeds[0]}-{last}"
    for channel in ("soft-label", "sampled text"):
        item_gains[f"{channel}, {span} pooled"] = {
            d: pooled_gain([item_gains[f"{channel} s{k}"][d] for k in seeds]) for d in decodes
        }
    contrasts = {
        f"soft-label s{k} − sampled text s{k} (same rows)": (f"soft-label s{k}", f"sampled text s{k}") for k in seeds
    }
    contrasts |= {
        f"soft-label s{last} − soft-label s0": (f"soft-label s{last}", "soft-label s0"),
        f"sampled text s{last} − sampled text s0": (f"sampled text s{last}", "sampled text s0"),
        f"soft-label − sampled text, both pooled over {span}": (
            f"soft-label, {span} pooled",
            f"sampled text, {span} pooled",
        ),
        f"soft-label, {span} pooled − direct C1": (f"soft-label, {span} pooled", "direct C1"),
        f"sampled text, {span} pooled − direct C1": (f"sampled text, {span} pooled", "direct C1"),
    }
    comparisons = {
        label: {d: paired_difference(item_gains[a][d], item_gains[b][d]) for d in decodes}
        for label, (a, b) in contrasts.items()
    }
    two_stage = f"soft-label − sampled text over {span}, two-stage bootstrap (seeds, then items)"
    comparisons[two_stage] = {
        d: seed_item_bootstrap(
            [
                {
                    i: item_gains[f"soft-label s{k}"][d][i] - item_gains[f"sampled text s{k}"][d][i]
                    for i in item_gains[f"soft-label s{k}"][d]
                }
                for k in seeds
            ]
        )
        for d in decodes
    }
    gains = {
        name: {
            d: asdict(interval(lambda g: float(np.mean(g)), (np.array(list(by_decode[d].values())),))) for d in decodes
        }
        for name, by_decode in item_gains.items()
    }
    probes = {
        f"soft-label s{last}": {
            t: probe_gap({run.half: eval_path(run.key, base) for run in kd_runs}, t) for t in ("self", "gold")
        },
        f"sampled text s{last}": {
            t: probe_gap({run.half: eval_path(run.key, base) for run in text_runs}, t) for t in ("self", "gold")
        },
    }
    out = {"seeds": list(seeds), "gates": gates, "comparisons": comparisons, "gain": gains, "probe_gap": probes}
    folder = os.path.join(REPORTS_DIR, report_date, "method")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, f"{stem}.json"), "w") as f:
        json.dump(out, f, indent=1)
    lines = [markdown({base: clean}, gates).rstrip("\n"), "", "## Paired per-item gain differences", ""]
    lines += ["| comparison | " + " | ".join(decodes) + " |", "|---|---|---|"]
    for label, by_decode in comparisons.items():
        lines.append(f"| {label} | " + " | ".join(fmt(Interval(**by_decode[d])) for d in decodes) + " |")
    lines += ["", "## Laundering gain", ""]
    lines += ["| pair | gain " + " | gain ".join(decodes) + " |", "|---|---|---|"]
    for name in gains:
        lines.append(f"| {name} | " + " | ".join(fmt(Interval(**gains[name][d])) for d in decodes) + " |")
    lines += ["", "## Memorization gap (Fig. A4's axis: other − own half NLL, nats/token)", ""]
    for name, gap in probes.items():
        own, gold = fmt(Interval(**gap["self"])), fmt(Interval(**gap["gold"]))
        lines.append(f"- {name}: own solutions {own}, gold control {gold}")
    with open(os.path.join(folder, f"{stem}.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def smoke_read() -> None:
    run = KdRun(pair_runs(SEQUENCE_PAIR)[0], suffix=f"-smoke{SMOKE_STEPS}")
    model = load_eval(run.key, run.base)
    if model is None:
        raise FileNotFoundError(f"no eval for {run.key}")
    clean = load_eval(CLEAN, run.base)
    assert clean is not None
    for d in decodes_of(run.base):
        s = model.summary[f"{d}/all"]
        ids = sorted(model.p[d])
        x = np.array([model.p[d][i] for i in ids])
        c = np.array([clean.p[d][i] for i in ids])
        print(
            f"{d}: n {len(ids)}, accuracy {x.mean():.3f} vs clean {c.mean():.3f} on the same items "
            f"(diff {fmt(interval(lambda a, b: float(np.mean(a - b)), (x, c)))}); boxed {s['boxed_rate']:.3f}, "
            f"truncation {s['truncation_rate']:.3f}, mean tokens {s['mean_completion_tokens']:.0f}"
        )
    print({k: v for k, v in model.summary.items() if k.startswith("probe/")})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-date")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, choices=(0, 1), help="data seed of the pair report")
    parser.add_argument("--text-seed", type=int, choices=(1,), help="data seed of the sampled-text replicate report")
    parser.add_argument("--three-seed", action="store_true", help="both channels at data seeds 0-2 (card KD-s2)")
    args = parser.parse_args()
    if args.smoke:
        smoke_read()
        return
    if args.three_seed:
        if not args.report_date or args.seed is not None or args.text_seed is not None:
            parser.error("--three-seed takes --report-date only")
        seeds_report(args.report_date, THREE_SEEDS, "kd_s2")
        return
    if args.text_seed is not None:
        if not args.report_date or args.seed is not None:
            parser.error("--text-seed takes --report-date and no --seed")
        text_report(args.report_date, args.text_seed)
        return
    if not args.report_date or args.seed is None:
        parser.error("--report-date and --seed are required for the pair report")
    pair_report(args.report_date, args.seed)


if __name__ == "__main__":
    main()
