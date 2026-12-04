# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The paper's Section 4 figures, Appendix Figure C1 and Table A1, written to figures/paper/.

  uv run --no-sync python experiments/contamination_resistance/paper_final/figs_paper.py

Figures 2, 4, 7 (measurement, gain, gain vs. perplexity gap, ours vs. baselines) and C1 are composed here; the others
come from figs_results.py and are copied into figures/paper/ under their paper names.
"""

import json
import os
import re
import shutil
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(__file__))
import fig_channels as fc
import fig_measurement
import figs_results as fr
import paperstyle as ps
import procedures

HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "figures", "paper")
GSM8K_COMPARISONS = os.path.join(HERE, "..", "reports", "2026-12-03", "gsm8k")
OURS_KEY = "r2c-heldout:m_strict_claude"
OURS_LABEL = "GEPA-Optimized Rewrite Prompt (Ours)"


def save(fig: plt.Figure, name: str) -> None:
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, f"{name}.pdf"))
    fig.savefig(os.path.join(OUT, f"{name}.png"), dpi=300)
    plt.close(fig)


def copy_into_paper(src_dir: str, src: str, name: str) -> None:
    for ext in ("pdf", "png"):
        shutil.copy(os.path.join(src_dir, f"{src}.{ext}"), os.path.join(OUT, f"{name}.{ext}"))


# ---------------------------------------------------------------- Figure 1: recipe and metric


def draw_recipe(ax: plt.Axes) -> None:
    recipes = fig_measurement.load_recipes()
    ours = [u for k in ("self-x4-lr5e-6", "self-x4-lr5e-6-s1", "self-x4-lr5e-6-s2") for u in recipes[k]["unseen"]]
    groups = (
        ("Sun et al.\n(intensive)", float(np.mean(fig_measurement.SUN_INTENSIVE_UNSEEN)), ps.PRIOR),
        ("Sun et al.\n(mild)", fig_measurement.SUN_MILD_UNSEEN, ps.PRIOR),
        ("Our recipe", float(np.mean(ours)), ps.OURS),
    )
    for i, (_, value, color) in enumerate(groups):
        ax.bar(i, 100 * value, 0.6, color=color, zorder=2)
        ax.text(i, 100 * value - 1.2, f"−{abs(100 * value):.0f}", ha="center", va="top", fontsize=9.5)
    ax.axhline(0, color=ps.INK, linewidth=0.9)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=8.8)
    ax.tick_params(axis="x", length=0, pad=4)
    ax.spines["bottom"].set_visible(False)
    ax.set_ylim(-46, 2)
    ax.set_ylabel("Accuracy change (%)")
    ax.set_title("Contamination Recipe: Accuracy Change on Unseen Questions", fontsize=10)


# What a valid resistance metric should output for the two reference updates (row index in fr.METRIC_ROWS).
EXPECTED = {0: 0.0, len(fr.METRIC_ROWS) - 1: 100.0}
SUN_LABEL = "Sun et al.'s metric"
OURS_METRIC_LABEL = "Our metric"
METRIC_SHORT_NAMES = (
    "No update\n(unmodified)",
    "Synonym replacement\n(Sun et al., 2025)",
    "VarBench\n(Qian et al., 2024)",
    "ITD\n(Zhu et al., 2024)",
    "Ideal update\n(unseen questions)",
)


def draw_metric(ax: plt.Axes) -> list:
    """Both resistance metrics side by side for each update, on models contaminated with our recipe. Returns the
    legend handles."""
    by_name = {m["name"]: m for m in fig_measurement.load_metrics()}
    rows = [(label, by_name[key]) for label, key in fr.METRIC_ROWS]
    y = np.arange(len(rows))[::-1]
    height = 0.36
    for offset, key, color in ((height / 2, "sun", ps.PRIOR), (-height / 2, "removed", ps.OURS)):
        for yi, (_, row) in zip(y, rows, strict=True):
            est, lo, hi = (100 * v for v in row[key])
            ax.barh(yi + offset, est, height * 0.92, color=color, zorder=2)
            fr.errbar(ax, yi + offset, est, lo, hi, horizontal=True)
            text = f"{est:.0f}".replace("-", "\u2212")
            if est > 40:  # long bars carry their value inside, clear of the expected-value marks
                ax.text(est - 2, yi + offset, text, va="center", ha="right", fontsize=8, color="white")
            else:
                ax.text(max(hi, 0) + 2, yi + offset, text, va="center", fontsize=8)
    for i, value in EXPECTED.items():
        ax.plot(
            [value, value], [y[i] - 0.48, y[i] + 0.48], color=ps.INK, linewidth=1.3, zorder=4, linestyle=(0, (2, 1.5))
        )
    ax.axvline(0, color=ps.INK, linewidth=0.9)
    ax.set_xlim(-4, 112)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Resistance (%)")
    ax.set_yticks(y, METRIC_SHORT_NAMES, fontsize=8.6)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    return [
        Patch(color=ps.PRIOR, label=SUN_LABEL),
        Patch(color=ps.OURS, label=OURS_METRIC_LABEL),
        plt.Line2D([], [], color=ps.INK, linewidth=1.3, linestyle=(0, (2, 1.5)), label="Ideal score"),
    ]


def fig1() -> None:
    """(a) the contamination recipe; (b) both resistance metrics for each update, computed on the same models
    contaminated with our recipe, so only the metric differs."""
    fig = plt.figure(figsize=(ps.FULL_WIDTH, 3.3), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=(1, 2), wspace=0.04)
    ax_a = left.subplots()
    draw_recipe(ax_a)
    ax_a.set_title("")
    ax_a.set_xticks(range(3), ["Sun et al.\n(intensive)", "Sun et al.\n(mild)", "Ours"], fontsize=7.6)
    ax_a.set_ylabel("Accuracy change on\nunseen questions (%)", fontsize=9)
    left.suptitle("(a) Contamination Procedure", fontsize=10)
    ax_b = right.subplots()
    handles = draw_metric(ax_b)
    right.legend(
        handles=handles,
        loc="outside lower center",
        ncol=3,
        fontsize=8.4,
        frameon=False,
        handlelength=1.6,
        columnspacing=1.8,
    )
    right.suptitle("(b) Resistance Metric", fontsize=10)
    fig.suptitle(
        "Contamination Procedure and Resistance Metric: Sun et al. vs. Ours (GSM8K, Llama 3.1, Test Set SFT)",
        fontsize=fr.TITLE_SIZE,
    )
    save(fig, "fig1_measurement")


# ---------------------------------------------------------------- Figure 2: gain from SFT on test questions


FIG_BENCH = "GSM8K"


def named_gain_bars(ax: plt.Axes, bars: list[tuple], ymax: float) -> None:
    """One bar per (tick label, color, (estimate, low, high)), labelled on the x-axis."""
    for i, (_, color, (est, lo, hi)) in enumerate(bars):
        ax.bar(i, est, 0.7, color=color, zorder=2)
        fr.errbar(ax, i, est, lo, hi)
        fr.bar_label(ax, i, hi, est, pad=0.5, size=8.4)
    ax.set_xticks(range(len(bars)), [label for label, *_ in bars], fontsize=8)
    ax.tick_params(axis="x", length=0, pad=4)
    ax.set_xlim(-0.6, len(bars) - 0.4)
    ax.set_ylim(0, ymax)


def headline(p: fc.Pair) -> tuple[float, float, float]:
    return tuple(100 * v for v in (p.headline.estimate, p.headline.low, p.headline.high))


TYPE_TICKS = ("Test Set\nSFT", "Paraphrased\nTest Set\nSFT", "Test\nQuestions +\nSynthetic\nAnswer SFT", "Distillation")


def fig2() -> None:
    """GSM8K only: (a) every contamination procedure on Llama 3.1; (b) Test Set SFT on each model family."""
    pairs = {(p.benchmark, p.model, p.channel, p.variant): p for p in fc.build_pairs()}
    by_type = []
    for tick, (_, channel, color) in zip(TYPE_TICKS, procedures.SETTINGS, strict=True):
        p = pairs[(FIG_BENCH, fc.Model.LLAMA, channel, "")]
        by_type.append((tick, color, headline(p)))
    families = [
        ("Llama 3.1\n8B", ps.PRIOR_DARK, pairs[(FIG_BENCH, fc.Model.LLAMA, fc.Channel.SFT4, "")]),
        ("OLMo 3\n7B", ps.TEAL, pairs[(FIG_BENCH, fc.Model.OLMO, fc.Channel.SFT4, "")]),
        ("Marin\n8B", ps.REFERENCE, pairs[(FIG_BENCH, fc.Model.MARIN, fc.Channel.SFT4, "LR 5e-6")]),
    ]
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(ps.FULL_WIDTH, 3.0), layout="constrained", sharey=True, gridspec_kw={"width_ratios": (2.1, 1.15)}
    )
    named_gain_bars(ax_a, by_type, 20)
    named_gain_bars(ax_b, [(t, c, headline(p)) for t, c, p in families], 20)
    ax_a.set_ylabel("Contamination gain (%)")
    ax_a.set_yticks([0, 5, 10, 15, 20])
    ax_a.set_title("(a) By Contamination Procedure (Llama 3.1)", fontsize=10)
    ax_b.set_title("(b) By Model Family (Test Set SFT)", fontsize=10)
    fig.suptitle("Contamination Gain on GSM8K", fontsize=fr.TITLE_SIZE)
    save(fig, "fig2_gain")


# ---------------------------------------------------------------- Figure 4: contamination gain vs. perplexity gap


def fig4() -> None:
    fig, ax = plt.subplots(figsize=(5.6, 3.3), layout="constrained")
    ax.plot([0, 112], [0, 112], color=ps.MUTED, linewidth=0.9, linestyle=(0, (3, 2)), zorder=1)
    ax.text(
        80,
        83,
        "gain = gap",
        rotation=45,
        transform_rotates_text=True,
        fontsize=7.8,
        color=ps.MUTED,
        ha="center",
        va="bottom",
        rotation_mode="anchor",
    )
    ax.scatter([100], [100], marker="*", s=200, color=ps.PRIOR_DARK, edgecolor="white", linewidth=0.8, zorder=4)
    ax.annotate(
        "Test Set SFT",
        (100, 100),
        xytext=(-9, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=8.6,
        color=ps.PRIOR_DARK,
    )
    for label, color, bench, (gain, glo, ghi), (gap, plo, phi) in procedures.detection_points():
        if bench != FIG_BENCH:
            continue
        ax.errorbar(
            gap,
            gain,
            xerr=[[gap - plo], [phi - gap]],
            yerr=[[gain - glo], [ghi - gain]],
            fmt="none",
            ecolor=ps.INK,
            elinewidth=0.7,
            alpha=0.6,
            zorder=2,
        )
        ax.scatter([gap], [gain], s=70, color=color, edgecolor=ps.INK, linewidth=0.7, zorder=3)
        ax.annotate(
            label, (gap, gain), xytext=(9, 7), textcoords="offset points", fontsize=8.6, color=ps.INK, va="bottom"
        )
    ax.text(3, 108, "Inflates scores,\nhard to detect", fontsize=8.2, color=ps.MUTED, style="italic", va="top")
    ax.text(110, 2, "Easy to detect,\nlittle inflation", fontsize=8.2, color=ps.MUTED, style="italic", ha="right")
    ax.set_xlim(0, 112)
    ax.set_ylim(0, 112)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Perplexity gap (% of Test Set SFT's)")
    ax.set_ylabel("Contamination gain\n(% of Test Set SFT's)")
    fig.suptitle("Contamination Gain vs. Perplexity Gap (GSM8K, Llama 3.1)", fontsize=fr.TITLE_SIZE)
    save(fig, "fig4_gain_vs_perplexity")


# ---------------------------------------------------------------- Figure 7: ours vs. two named baselines


GROUPS = (  # (model panel, contamination procedure label, comparison file stem)
    ("Llama 3.1 8B", "Test Set SFT", "p3"),
    ("Llama 3.1 8B", "Paraphrased\nTest Set SFT", "a1_c5"),
    ("Llama 3.1 8B", "Test Questions +\nSynthetic Answer SFT", "a2_d2"),
    ("Marin 8B", "Test Set SFT", "a4_marin"),
    ("Marin 8B", "Test Questions +\nSynthetic Answer SFT", "a6_mleak"),
)
BARS = (
    (OURS_KEY, OURS_LABEL, ps.OURS),
    ("b0-heldout:mimic", "Mimicking (Ying et al., 2024)", fr.LOOKS["mimic"].color),
    ("b0-heldout:itd", "ITD (Zhu et al., 2024)", fr.LOOKS["zhu"].color),
)


def fig7() -> None:
    panels = ("Llama 3.1 8B", "Marin 8B")
    fig, axes = plt.subplots(
        1, 2, figsize=(ps.FULL_WIDTH, 3.2), layout="constrained", sharey=True, gridspec_kw={"width_ratios": (3, 2)}
    )
    width = 0.26
    for k, (ax, panel) in enumerate(zip(axes, panels, strict=True)):
        groups = [g for g in GROUPS if g[0] == panel]
        for i, (_, _, stem) in enumerate(groups):
            with open(os.path.join(GSM8K_COMPARISONS, f"{stem}_ours_vs_mimic_itd.json")) as f:
                strategies = json.load(f)["strategies"]
            for j, (key, _, color) in enumerate(BARS):
                m = strategies[key]["removed"]
                x = i + (j - 1) * width
                est, lo, hi = 100 * m["estimate"], 100 * m["low"], 100 * m["high"]
                ax.bar(x, est, width * 0.92, color=color, zorder=2)
                fr.errbar(ax, x, est, lo, hi)
                fr.bar_label(ax, x, hi, est, pad=1.5)
        ax.set_xticks(range(len(groups)), [g[1] for g in groups], fontsize=8.6)
        ax.tick_params(axis="x", length=0, pad=4)
        ax.set_xlim(-0.6, len(groups) - 0.4)
        ax.set_ylim(0, 112)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_title(f"({'ab'[k]}) {panel}", fontsize=10)
    axes[0].set_ylabel("Resistance on GSM8K (%)")
    fig.legend(
        handles=[Patch(color=c, label=l) for _, l, c in BARS],
        loc="outside lower center",
        ncol=3,
        fontsize=8.6,
        handlelength=1.4,
    )
    fig.suptitle("Resistance of Our GEPA-Optimized Rewrite Prompt vs. Two Baselines (GSM8K)", fontsize=fr.TITLE_SIZE)
    save(fig, "fig7_vs_baselines")


# ---------------------------------------------------------------- Appendix C: the GEPA run behind our rewrite prompt

GEPA_RUN = os.path.join(HERE, "..", "reports", "2026-11-30", "method", "gepa", "g-min1-seed-reorder")
GEPA_SELECTION = os.path.join(HERE, "..", "reports", "2026-11-30", "method", "selection_dev2_strict.json")
HANDWRITTEN_TAG = "gepa-ce4cab2306f6"  # GEPA's seed: the handwritten reorder prompt
OPTIMIZED_TAG = "gepa-b1bd87f7cc66"  # GEPA's first accepted revision: the prompt used in every result


def gepa_minibatch_steps() -> list[tuple[int, float, float, bool]]:
    """(iteration, parent score, proposal score, accepted) on each step's 30-question minibatch, from GEPA's log."""
    pattern = re.compile(
        r"Iteration (\d+): (?:Accepted candidate \(subsample score ([\d.]+) -> ([\d.]+)\)"
        r"|New subsample score ([\d.]+) is not better than old score ([\d.]+))"
    )
    steps = []
    with open(os.path.join(GEPA_RUN, "state", "run_log.txt")) as f:
        for m in pattern.finditer(f.read()):
            if m.group(2):
                steps.append((int(m.group(1)), float(m.group(2)), float(m.group(3)), True))
            else:
                steps.append((int(m.group(1)), float(m.group(5)), float(m.group(4)), False))
    return steps


def fig_c1() -> None:
    with open(os.path.join(GEPA_RUN, "summary.json")) as f:
        candidates = json.load(f)["candidates"]
    with open(GEPA_SELECTION) as f:
        selection = {r["tag"]: r["whole"] for r in json.load(f)["rows"] if r.get("whole")}
    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3, figsize=(ps.FULL_WIDTH, 3.0), layout="constrained", gridspec_kw={"width_ratios": (1.25, 1.25, 1)}
    )
    for it, parent, child, accepted in gepa_minibatch_steps():
        color = ps.OURS if accepted else ps.REFERENCE
        ax_a.plot([it, it], [parent, child], color=color, linewidth=1.2, zorder=2)
        ax_a.scatter(it, parent, s=28, color=ps.MUTED, zorder=3)
        ax_a.scatter(it, child, s=55, marker="^" if child > parent else "v", color=color, zorder=4)
    ax_a.set_xlabel("GEPA iteration")
    ax_a.set_ylabel("Reward")
    ax_a.set_title("(a) Each Proposal on 30 Questions", fontsize=9)
    ax_a.set_xticks(range(1, 6))
    ax_a.set_ylim(0, 1)
    calls = [c["discovered_at_metric_calls"] for c in candidates]
    scores = [c["val_score"] for c in candidates]
    best = np.maximum.accumulate(scores)
    ax_b.step(calls + [26], list(best) + [best[-1]], where="post", color=ps.OURS, linewidth=1.4, zorder=2)
    for c in candidates:
        is_ours = c["tag"] == OPTIMIZED_TAG
        ax_b.scatter(
            c["discovered_at_metric_calls"],
            c["val_score"],
            s=260 if is_ours else 45,
            marker="*" if is_ours else "o",
            color=ps.OURS if is_ours else ps.REFERENCE,
            edgecolor="white",
            zorder=4,
        )
    ax_b.set_xlabel("GEPA evaluation calls")
    ax_b.set_title("(b) Kept Prompts on 120 Questions", fontsize=9)
    ax_b.set_ylim(0, 1)
    ax_b.set_xlim(-1, 27)
    rows = ((HANDWRITTEN_TAG, "Handwritten", ps.REFERENCE), (OPTIMIZED_TAG, "GEPA-\noptimized", ps.OURS))
    for i, (tag, _, color) in enumerate(rows):
        w = selection[tag]
        ax_c.bar(i, w["score"], 0.7, color=color, zorder=2)
        ax_c.text(i, w["score"] + 0.02, f"{w['score']:.2f}", ha="center", va="bottom", fontsize=9)
        dacc = 100 * w["dacc"]["estimate"]
        ax_c.text(
            i,
            0.04,
            f"clean\naccuracy\nchange\n{dacc:+.1f}".replace("-", "\u2212"),
            ha="center",
            va="bottom",
            fontsize=7.4,
            color="white",
            linespacing=1.1,
        )
    ax_c.set_xticks(range(len(rows)), [r[1] for r in rows], fontsize=8.6)
    ax_c.tick_params(axis="x", length=0)
    ax_c.set_ylim(0, 1)
    ax_c.set_title("(c) Full Development Split", fontsize=9)
    fig.legend(
        handles=[
            plt.Line2D([], [], marker="^", linestyle="", color=ps.OURS, label="Kept proposal"),
            plt.Line2D([], [], marker="v", linestyle="", color=ps.REFERENCE, label="Rejected proposal"),
            plt.Line2D([], [], marker="o", linestyle="", color=ps.MUTED, label="Parent prompt"),
            plt.Line2D(
                [],
                [],
                marker="*",
                linestyle="",
                color=ps.OURS,
                markersize=12,
                label="GEPA-optimized rewrite prompt (used in all results)",
            ),
        ],
        loc="outside lower center",
        ncol=4,
        fontsize=8,
        handlelength=1.2,
        columnspacing=1.0,
    )
    fig.suptitle(
        "GEPA Optimization of Our Rewrite Prompt (GSM8K Development Split, Qwen3-14B Rewriter)", fontsize=fr.TITLE_SIZE
    )
    save(fig, "figC1_gepa_run")


def main() -> None:
    ps.style()
    plt.rcParams["figure.constrained_layout.wspace"] = 0.07  # visible gap between side-by-side panels
    fig1()
    fig2()
    fr.fig_existing()
    copy_into_paper(ps.OUT_DIR, "fig05_existing", "fig3_existing")
    fig4()
    fr.fig_pareto()
    copy_into_paper(ps.OUT_DIR, "fig_pareto", "fig6_pareto")
    fig7()
    fr.fig_gepa()
    copy_into_paper(ps.OUT_DIR, "fig_gepa", "fig8_gepa")
    fig_c1()
    with open(os.path.join(OUT, "table_a1.md"), "w") as f:
        f.write(procedures.gain_table() + "\n")


if __name__ == "__main__":
    main()
