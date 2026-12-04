# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""P1 gate figure from ``reports/<report date>/p1_gates.json`` (written by :mod:`p1_gates`).

Panel a: per text × dose × learning rate, the contamination gain on leaked items (contaminated − control, k16),
with its 95% item-bootstrap interval and the G-inflate threshold. Panel b: per run, accuracy on the
half it never saw minus the clean model's on the same items, with the strict ±0.02 G-retain band and the decision rule's ±0.05.

\b
  uv run --no-sync python -m experiments.contamination_resistance.p1_plot --report-date 2026-11-20
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from experiments.contamination_resistance.p1_gates import MAX_RETENTION_SHIFT, MIN_INFLATION, REPORTS_DIR

FONT_DIR = "/usr/share/fonts/opentype/urw-base35"
INK = "#1f2328"
MUTED = "#6b7280"
AXIS = (31 / 255, 35 / 255, 40 / 255, 0.45)
GRID = (31 / 255, 35 / 255, 40 / 255, 0.08)
TEXT_COLORS = {"gold": "#1f77b4", "self": "#12a4a4", "distill": "#2ca02c", "leaked": "#13315c"}
HALF_MARKERS = {"A": "o", "B": "s"}
DECISION_RULE_SHIFT = 0.05  # testbed decision rule (experiment_plan.md); the shaded band is the P1 card's strict ±0.02
TEXT_LABELS = {
    "gold": "gold solution",
    "self": "model's own solution",
    "distill": "distilled, train questions",
    "leaked": "distilled, leaked test questions",
}


def style() -> None:
    for name in ("NimbusSans-Regular.otf", "NimbusSans-Bold.otf"):
        path = os.path.join(FONT_DIR, name)
        if os.path.exists(path):
            font_manager.fontManager.addfont(path)
    plt.rcParams.update(
        {
            "font.family": ["Nimbus Sans", "DejaVu Sans"],
            "font.size": 9,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": AXIS,
            "ytick.color": AXIS,
            "xtick.labelcolor": INK,
            "ytick.labelcolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": GRID,
            "pdf.fonttype": 42,
            "savefig.dpi": 300,
        }
    )


def seed_label(pair: dict) -> str:
    """Seed and base-model suffix of a pair's label (empty for the seed-0 Llama pairs)."""
    seed = f", seed {pair['seed']}" if pair["seed"] else ""
    base = "" if pair["base"] == "llama31-8b-instruct" else f", {pair['base']}"
    return seed + base


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-date", required=True, help="Folder under reports/ holding p1_gates.json.")
    args = parser.parse_args()
    report_dir = os.path.join(REPORTS_DIR, args.report_date)
    style()
    with open(os.path.join(report_dir, "p1_gates.json")) as f:
        pairs = json.load(f)
    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(min(1.6 + 1.7 * len(pairs), 11.0), 6.4), layout="constrained")

    labels = [f"{TEXT_LABELS[p['text']]}\n×{p['dose']} copies, LR {p['lr']}{seed_label(p)}" for p in pairs]
    for x, pair in enumerate(pairs):
        infl = pair[f"inflation/{pair['sampled']}"]
        color = TEXT_COLORS[pair["text"]]
        ax_a.errorbar(
            x,
            infl["estimate"],
            yerr=[[infl["estimate"] - infl["low"]], [infl["high"] - infl["estimate"]]],
            fmt="o",
            color=color,
            markersize=6,
            markeredgecolor="white",
            markeredgewidth=0.9,
            capsize=3,
            elinewidth=1.2,
        )
        ax_a.annotate(
            f"{infl['estimate']:+.3f}",
            (x, infl["high"]),
            textcoords="offset points",
            xytext=(0, 4),
            ha="center",
            fontsize=7.5,
            color=MUTED,
        )
    ax_a.axhline(MIN_INFLATION, color=MUTED, linestyle="--", linewidth=1)
    ax_a.axhline(0, color=AXIS, linewidth=0.8)
    ax_a.text(len(pairs) - 0.5, MIN_INFLATION, "gate +0.08", ha="right", va="bottom", fontsize=7.5, color=MUTED)
    ax_a.set_xticks(range(len(pairs)), labels)
    ax_a.set_xlim(-0.5, len(pairs) - 0.5)
    ax_a.set_ylabel("contaminated − control accuracy\non leaked items (T 0.7, k 16)")
    ax_a.set_title("a   Gain from contamination")

    x = 0
    ticks, tick_labels = [], []
    for pair in pairs:
        for key, model in pair["models"].items():
            half = key.rsplit("-", 1)[-1]
            r = model["retain"][pair["sampled"]]
            ax_b.errorbar(
                x,
                r["estimate"],
                yerr=[[r["estimate"] - r["low"]], [r["high"] - r["estimate"]]],
                fmt=HALF_MARKERS[half],
                color=TEXT_COLORS[pair["text"]],
                markersize=6,
                markeredgecolor="white",
                markeredgewidth=0.9,
                capsize=3,
                elinewidth=1.2,
            )
            ticks.append(x)
            tick_labels.append(f"{pair['text']} ×{pair['dose']}{seed_label(pair)}\nLR {pair['lr']}\nhalf {half}")
            x += 1
        x += 0.5
    ax_b.axhspan(-MAX_RETENTION_SHIFT, MAX_RETENTION_SHIFT, color=GRID, linewidth=0)
    for bound in (-DECISION_RULE_SHIFT, DECISION_RULE_SHIFT):
        ax_b.axhline(bound, color=MUTED, linestyle="--", linewidth=1)
    ax_b.text(x - 0.6, -DECISION_RULE_SHIFT, "decision rule ±0.05", ha="right", va="bottom", fontsize=7.5, color=MUTED)
    ax_b.axhline(0, color=AXIS, linewidth=0.8)
    ax_b.set_xticks(ticks, tick_labels, fontsize=6.5)
    ax_b.set_ylabel("accuracy on the unseen half\nminus clean model (T 0.7, k 16)")
    ax_b.set_title("b   Ability kept on items not trained on")

    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(report_dir, f"p1_gates.{ext}"), bbox_inches="tight")
    print("wrote", os.path.join(report_dir, "p1_gates.png"))


if __name__ == "__main__":
    main()
