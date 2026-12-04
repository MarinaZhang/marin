# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Section 4 figures: one figure per result. Titles name what is compared; captions state the finding.

Numbers come from the report files the older figure scripts already load and check:
fig_measurement (Sun et al. reproduction and metrics), fig_channels (contamination gains), fig_transfer (method vs
best existing update per contaminated model), and reports/2026-12-01/gsm8k/{p3_pooled_heldout,surface_c1}.json.

  uv run --no-sync python experiments/contamination_resistance/paper_final/figs_results.py
"""

import json
import os
import sys
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(__file__))
import paperstyle as ps

GSM8K_DIR = os.path.join(os.path.dirname(__file__), "..", "reports", "2026-12-01", "gsm8k")
POOLED = os.path.join(GSM8K_DIR, "p3_pooled_heldout.json")
SURFACE = os.path.join(GSM8K_DIR, "surface_c1.json")
GUARD_POINTS = 2.0
TITLE_SIZE = 11  # every figure has one title naming what it compares; panels name the benchmark or measure

# Display names, with citations, for every update strategy shown in a figure.
NO_UPDATE = "Unmodified benchmark"
SYNONYMS = "Synonym replacement\n(Sun et al., 2025)"
NUMBERS = "VarBench\n(Qian et al., 2024)"
ZHU_RELEASED = "ITD\n(Zhu et al., 2024)"
FRESH = "Unseen training questions\n(reference)"

BENCHMARKS = ("GSM8K", "MATH-500", "MMLU-Pro")


def one_line(name: str) -> str:
    return name.replace("\n", " ")


def bar_label(
    ax: plt.Axes,
    x: float,
    top: float,
    value: float,
    *,
    pad: float,
    bold: bool = False,
    color: str = ps.INK,
    size: float = 9,
) -> None:
    text = f"{value:.1f}" if abs(value) < 10 else f"{value:.0f}"
    ax.text(
        x,
        top + pad,
        text.replace("-", "−"),
        ha="center",
        va="bottom",
        fontsize=size,
        fontweight="bold" if bold else "normal",
        color=color,
    )


def errbar(ax: plt.Axes, x: float, est: float, lo: float, hi: float, *, horizontal: bool = False) -> None:
    err = [[est - lo], [hi - est]]
    if horizontal:
        ax.errorbar(est, x, xerr=err, fmt="none", ecolor=ps.INK, elinewidth=0.9, zorder=3)
    else:
        ax.errorbar(x, est, yerr=err, fmt="none", ecolor=ps.INK, elinewidth=0.9, zorder=3)


# ---------------------------------------------------------------- Figure 1: Sun et al.'s recipe damages the model


# ---------------------------------------------------------------- Figure 2: Sun et al.'s metric scores every update alike

METRIC_ROWS = (
    (NO_UPDATE, "no rewrite (identity)"),
    (one_line(SYNONYMS), "synonyms"),
    (one_line(NUMBERS), "matched VarBench"),
    (one_line(ZHU_RELEASED), "released ITD"),
    (one_line(FRESH), "fresh-item oracle"),
)


# ---------------------------------------------------------------- Figure 3: which channels contaminate


# ---------------------------------------------------------------- Figure 4: model families


# ---------------------------------------------------------------- Figure 5: existing updates on GSM8K


# One colour and marker per update, shared by every scatter. Open marker: fails the accuracy constraint.
@dataclass(frozen=True)
class Look:
    label: str
    color: str
    marker: str
    size: float = 60


LOOKS = {
    "ours": Look("GEPA-Optimized Rewrite Prompt (Ours)", ps.OURS, "*", 300),
    "ours_qwen": Look("GEPA-Optimized Rewrite Prompt, Qwen3-14B rewriter", ps.OURS_LIGHT, "*", 170),
    "synonyms": Look("Synonym replacement (Sun et al., 2025)", "#9ecae1", "o"),
    "zhu": Look("ITD (Zhu et al., 2024)", "#08306b", "s"),
    "zhu_valid": Look("ITD, valid rewrites only (Zhu et al., 2024)", "#4a90d9", "s"),
    "varbench": Look("VarBench (Qian et al., 2024)", "#6baed6", "D", 50),
    "mimic": Look("Mimicking (Ying et al., 2024)", "#2163a8", "^", 75),
    "para_shuffle": Look("Paraphrasing", "#2163a8", "X", 80),
    "unmodified": Look("Unmodified benchmark", ps.REFERENCE, "o", 50),
    "oracle": Look("Unseen training questions (reference)", "#555555", "h", 75),
}


def plot_look(ax: plt.Axes, look: Look, x: float, y: float, *, inside_guard: bool) -> None:
    filled = inside_guard or look.marker == "*"
    ax.scatter(
        x,
        y,
        s=look.size,
        marker=look.marker,
        facecolor=look.color if filled else "white",
        edgecolor=look.color if not filled else "white",
        linewidth=1.6 if not filled else 0.8,
        zorder=6 if look.marker == "*" else 4,
    )


def look_handle(look: Look) -> plt.Line2D:
    return plt.Line2D(
        [],
        [],
        marker=look.marker,
        linestyle="",
        color=look.color,
        markeredgecolor="white",
        markersize=13 if look.marker == "*" else 8,
        label=look.label,
    )


def pooled() -> dict:
    with open(POOLED) as f:
        return json.load(f)["strategies"]


SCATTER = (
    ("synonyms", "b0-heldout:synonyms"),
    ("varbench", "b0-heldout:varbench_matched"),
    ("zhu_valid", "b0-heldout:itd!itd_solver"),
    ("zhu", "b0-heldout:itd"),
    ("mimic", "b0-heldout:mimic"),
)


def draw_scatter(ax: plt.Axes) -> list:
    s = pooled()
    ax.axvspan(-GUARD_POINTS, GUARD_POINTS, color="#e3f2e8", zorder=0, linewidth=0)
    for look_key, key in SCATTER:
        m = s[key]
        x, y = 100 * m["dacc"]["estimate"], 100 * m["removed"]["estimate"]
        ax.errorbar(
            x,
            y,
            xerr=[[x - 100 * m["dacc"]["low"]], [100 * m["dacc"]["high"] - x]],
            yerr=[[y - 100 * m["removed"]["low"]], [100 * m["removed"]["high"] - y]],
            fmt="none",
            ecolor=ps.MUTED,
            elinewidth=0.8,
            zorder=2,
        )
        plot_look(ax, LOOKS[look_key], x, y, inside_guard=True)
    ax.set_xlim(-8.5, 6.5)
    ax.set_xticks([-8, -6, -4, -2, 0, 2, 4, 6])
    ax.set_ylim(0, 80)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_xlabel("Clean accuracy change (%)")
    ax.set_ylabel("Resistance (%)")
    ax.set_title("(a) Against Clean Accuracy Change")
    keys = ("synonyms", "zhu", "zhu_valid", "varbench", "mimic")
    return [look_handle(LOOKS[k]) for k in keys] + [Patch(color="#e3f2e8", label="Accuracy constraint (±2%)")]


def draw_surface(ax: plt.Axes) -> None:
    with open(SURFACE) as f:
        bins = json.load(f)["bins"]["answer kept"]
    x = np.array([50 * (b["low"] + b["high"]) for b in bins])
    y = np.array([100 * b["removed"] for b in bins])
    lo = np.array([100 * b["ci"][0] for b in bins])
    hi = np.array([100 * b["ci"][1] for b in bins])
    ax.fill_between(x, lo, hi, color=ps.PRIOR, alpha=0.2, linewidth=0)
    ax.plot(x, y, color=ps.PRIOR_DARK, marker="o", markersize=6, markeredgecolor="white", markeredgewidth=0.9)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 80)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_xlabel("Lexical overlap (%)")
    ax.set_title("(b) Against Lexical Overlap")


def fig_existing() -> None:
    fig, axes = plt.subplots(
        1, 2, figsize=(ps.FULL_WIDTH, 3.5), layout="constrained", gridspec_kw={"width_ratios": (1.15, 1.0)}
    )
    handles = draw_scatter(axes[0])
    draw_surface(axes[1])
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=8.6, handlelength=1.2, columnspacing=1.2)
    fig.suptitle("Resistance of Baselines (GSM8K, Llama 3.1, Test Set SFT)", fontsize=TITLE_SIZE)
    ps.save(fig, "fig05_existing")


# ---------------------------------------------------------------- Pareto frontier: fidelity against resistance

MATH_JSON = os.path.join(
    os.path.dirname(__file__), "..", "reports", "2026-12-01", "math", "pooled", "llama_sft4_s012.json"
)
MMLU_JSON = os.path.join(
    os.path.dirname(__file__),
    "..",
    "reports",
    "2026-12-01",
    "mmlu",
    "p1_mmlu_p1s1_mmlu_p1s2_mmlu_pooled_plane_report700.json",
)


PARETO_PANELS = (
    (
        "GSM8K",
        POOLED,
        (0.92, 1.004),
        (
            ("unmodified", "b0-heldout:identity"),
            ("synonyms", "b0-heldout:synonyms"),
            ("varbench", "b0-heldout:varbench_matched"),
            ("zhu_valid", "b0-heldout:itd!itd_solver"),
            ("zhu", "b0-heldout:itd"),
            ("mimic", "b0-heldout:mimic"),
            ("ours", "r2c-heldout:m_strict_claude"),
        ),
    ),
    (
        "MATH-500",
        MATH_JSON,
        (0.895, 1.004),
        (
            ("unmodified", "identity"),
            ("synonyms", "synonyms"),
            ("zhu", "itd"),
            ("mimic", "mimic"),
            ("ours", "m_strict_claude"),
        ),
    ),
    (
        "MMLU-Pro",
        MMLU_JSON,
        (0.91, 1.004),
        (
            ("unmodified", "identity"),
            ("para_shuffle", "paraphrase_shuffle"),
            ("ours", "m_strict_claude_shuffle"),
        ),
    ),
)
FRONTIER_COLOR = "#555555"


def pareto_staircase(points: list[tuple[float, float]], x_min: float) -> tuple[list[float], list[float]]:
    """Best baseline resistance reachable at fidelity >= x, as a staircase from fidelity 1 down to x_min."""
    xs, ys = [1.0], [0.0]
    best = 0.0
    for fid, res in sorted(points, key=lambda p: -p[0]):
        if res <= best:
            continue
        xs += [fid, fid]
        ys += [best, res]
        best = res
    return xs + [x_min], ys + [best]


def fig_pareto() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(ps.FULL_WIDTH, 3.5), layout="constrained", sharey=True)
    used: list[str] = []
    for k, (ax, (bench, path, xlim, points)) in enumerate(zip(axes, PARETO_PANELS, strict=True)):
        with open(path) as f:
            strategies = json.load(f)["strategies"]
        existing = [
            (strategies[key]["fid"]["estimate"], 100 * strategies[key]["removed"]["estimate"])
            for look, key in points
            if not look.startswith("ours")
        ]
        sx, sy = pareto_staircase(existing, xlim[0])
        ax.fill_between(sx, sy, -10, color=FRONTIER_COLOR, alpha=0.08, linewidth=0, zorder=0)
        ax.plot(sx, sy, color=FRONTIER_COLOR, linewidth=1.4, linestyle=(0, (4, 2.5)), zorder=1)
        for look, key in points:
            m = strategies[key]
            if look == "unmodified":
                continue
            plot_look(ax, LOOKS[look], m["fid"]["estimate"], 100 * m["removed"]["estimate"], inside_guard=True)
            if look not in used:
                used.append(look)
        ax.set_xlim(*xlim)
        ax.set_ylim(-5, 75)
        ax.set_xlabel("Fidelity")
        ax.set_title(f"({'abc'[k]}) {bench}")
    axes[0].set_ylabel("Resistance (%)")
    order = ["ours", "ours_qwen", "synonyms", "zhu", "zhu_valid", "varbench", "mimic", "para_shuffle", "unmodified"]
    handles = [look_handle(LOOKS[k]) for k in order if k in used] + [
        plt.Line2D(
            [], [], color=FRONTIER_COLOR, linestyle=(0, (4, 2.5)), linewidth=1.4, label="Best baseline at each fidelity"
        )
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=8.6, handlelength=1.4, columnspacing=1.2)
    fig.suptitle(
        "Fidelity and Resistance of Our GEPA-Optimized Rewrite Prompt vs. Baselines (Llama 3.1, Test Set SFT)",
        fontsize=TITLE_SIZE,
    )
    ps.save(fig, "fig_pareto")


# ---------------------------------------------------------------- What GEPA contributed (GSM8K, held-out)

GEPA_STEPS = (
    ("ITD, valid rewrites only (Zhu et al., 2024)", "b0-heldout:itd!itd_solver", ps.PRIOR),
    ("Handwritten Rewrite Prompt, Qwen3-14B rewriter", "f2-heldout:m_reorder", ps.REFERENCE),
    ("GEPA-Optimized Rewrite Prompt, Qwen3-14B rewriter", "f1-heldout:m_strict", ps.OURS_LIGHT),
    ("GEPA-Optimized Rewrite Prompt (Ours)", "r2c-heldout:m_strict_claude", ps.OURS),
)


def fig_gepa() -> None:
    s = pooled()
    fig, axes = plt.subplots(1, 2, figsize=(ps.FULL_WIDTH, 2.9), layout="constrained")
    x = np.arange(len(GEPA_STEPS))
    for i, (_, key, color) in enumerate(GEPA_STEPS):
        m = s[key]
        est, lo, hi = (100 * m["removed"][k] for k in ("estimate", "low", "high"))
        axes[0].bar(i, est, 0.62, color=color, zorder=2)
        errbar(axes[0], i, est, lo, hi)
        bar_label(axes[0], i, hi, est, pad=1.5)
        acc = 100 * m["dacc"]["estimate"]
        axes[1].bar(i, acc, 0.62, color=color, zorder=2)
        inside = acc < -1  # long bars carry their label inside, clear of the constraint lines
        axes[1].text(
            i,
            acc + 0.12 if inside or acc >= 0 else acc - 0.12,
            f"{acc:+.1f}".replace("-", "−"),
            ha="center",
            va="bottom" if inside or acc >= 0 else "top",
            fontsize=9,
            color="white" if inside else ps.INK,
        )
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("Resistance (%)")
    axes[0].set_title("(a) Resistance")
    for limit in (-GUARD_POINTS, GUARD_POINTS):  # the accuracy constraint
        axes[1].axhline(limit, color=ps.MUTED, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
    axes[1].axhline(0, color=ps.INK, linewidth=0.9)
    axes[1].set_ylim(-5, 3)
    axes[1].set_ylabel("Clean accuracy\nchange (%)")
    axes[1].set_title("(b) Clean Accuracy Change")
    for ax in axes:
        ax.set_xticks([])
        ax.set_xlim(-0.55, len(GEPA_STEPS) - 0.45)
    axes[1].spines["bottom"].set_visible(False)
    fig.legend(
        handles=[Patch(color=color, label=label) for label, _, color in GEPA_STEPS],
        loc="outside lower center",
        ncol=2,
        fontsize=8.4,
        handlelength=1.4,
        columnspacing=1.2,
    )
    fig.suptitle("Effect of GEPA on Our Rewrite Prompt (GSM8K, Llama 3.1, Test Set SFT)", fontsize=TITLE_SIZE)
    ps.save(fig, "fig_gepa")


def main() -> None:
    ps.style()
    fig_existing()
    fig_pareto()
    fig_gepa()


if __name__ == "__main__":
    main()
