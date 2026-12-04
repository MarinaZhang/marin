# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Contamination procedures shared by Figures 2 and 4 and Table A1: their order, colors, gain table and the
perplexity-gap points. Values come from the same report files as figs_results.py (via fig_channels.build_pairs)."""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import fig_channels as fc
import figs_results as fr
import paperstyle as ps

BENCHMARKS = ("GSM8K", "MATH-500")
# Every contamination procedure, in the order Figures 2 and 4 and Table A1 use.
SETTINGS = (
    ("Test Set SFT", fc.Channel.SFT4, ps.PRIOR_DARK),
    ("Paraphrased Test Set SFT", fc.Channel.PARA4, ps.PRIOR),
    ("Test Questions + Synthetic Answer SFT", fc.Channel.LEAK4, ps.TEAL),
    ("Distillation", fc.Channel.LAUNDER_TEXT, ps.REFERENCE),  # sequence-level; logit-based is in Table A1 only
)


def gain_table() -> str:
    """Table A1 (markdown): contamination gain and unseen-question accuracy change of every contaminated model."""
    names = {c: label for label, c, _ in SETTINGS}
    names[fc.Channel.SFT1] = "Test Set SFT, one copy"
    names[fc.Channel.LEAK1] = "Test Questions + Synthetic Answer SFT, one copy"
    names[fc.Channel.LAUNDER_SOFT] = "Distillation, logit-based"
    order = [c for _, c, _ in SETTINGS] + [fc.Channel.LAUNDER_SOFT, fc.Channel.SFT1, fc.Channel.LEAK1]
    models = {fc.Model.LLAMA: "Llama 3.1 8B", fc.Model.OLMO: "OLMo 3 7B", fc.Model.MARIN: "Marin 8B"}
    lrs = {"LR 5e-6": " (learning rate 5×10⁻⁶)", "LR 1e-5": " (learning rate 1×10⁻⁵)"}

    def fmt(v: float) -> str:
        return f"{v:+.1f}".replace("-", "−") if v else "0.0"

    lines = [
        "| Model | Benchmark | Contamination procedure | Contamination gain (points) [95% CI] | Accuracy change on unseen questions (points) | Data seeds |",
        "|---|---|---|---|---|---|",
    ]
    pairs = sorted(
        fc.build_pairs(),
        key=lambda p: (list(models).index(p.model), fr.BENCHMARKS.index(p.benchmark), order.index(p.channel), p.variant),
    )
    for p in pairs:
        est, lo, hi = (100 * v for v in (p.headline.estimate, p.headline.low, p.headline.high))
        gain = f"{est:.1f} [{lo:.1f}, {hi:.1f}]".replace("-", "−")
        unseen = fmt(100 * float(np.mean(p.retention)))
        mark = " ‡" if p.fails_retention else ""
        name = names[p.channel] + lrs.get(p.variant, "")
        lines.append(
            f"| {models[p.model]} | {p.benchmark} | {name} | {gain} | {unseen}{mark} | {max(len(p.seeds), 1)} |"
        )
    return "\n".join(lines)


def signal_relative_ci() -> dict:
    """95% intervals of the distilled students' perplexity gap, as a fraction of its estimate (same probe files as
    fig_channels.build_shares)."""
    reports = os.path.join(os.path.dirname(__file__), "..", "reports", "2026-12-01")
    with open(os.path.join(reports, "method", "kd_gates.json")) as f:
        gsm = json.load(f)["probe_gap"]
    with open(os.path.join(reports, "math", "kd_compare.json")) as f:
        math = json.load(f)["probe_gap"]

    def rel(d: dict) -> tuple[float, float]:
        return d["low"] / d["estimate"], d["high"] / d["estimate"]

    return {
        ("GSM8K", fc.Channel.LAUNDER_TEXT): rel(gsm["sequence-level"]["self"]),
        ("MATH-500", fc.Channel.LAUNDER_TEXT): rel(math["sequence"]),
    }


DETECTION_TYPES = (("Distillation", fc.Channel.LAUNDER_TEXT, ps.REFERENCE),)


def detection_points() -> list[tuple]:
    """(label, color, benchmark, (gain, low, high), (gap, low, high)) per procedure in DETECTION_TYPES, with the
    contamination gain and perplexity gap each as % of Test Set SFT's value on the same benchmark (Llama 3.1)."""
    all_pairs = fc.build_pairs()
    shares = {(s.benchmark, s.channel): s for s in fc.build_shares(all_pairs)}
    pairs = {(p.benchmark, p.channel): p for p in all_pairs if p.model == fc.Model.LLAMA and not p.variant}
    gap_ci = signal_relative_ci()
    points = []
    for label, channel, color in DETECTION_TYPES:
        for bench in BENCHMARKS:
            share = shares[(bench, channel)]
            gain, gap = 100 * share.gain_share, 100 * share.gap_share
            h = pairs[(bench, channel)].headline  # interval of the numerator; Test Set SFT's value held fixed
            lo, hi = gap_ci[(bench, channel)]
            points.append(
                (
                    label,
                    color,
                    bench,
                    (gain, gain * h.low / h.estimate, gain * h.high / h.estimate),
                    (gap, gap * lo, gap * hi),
                )
            )
    return points
