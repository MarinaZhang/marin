# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""fig_measurement: does Sun et al.'s protocol measure contamination resistance? (RQ1, Q1 and Q2)

(a) Training recipe: accuracy on unseen test items minus the clean model vs contamination gain.
(b) Resistance metric: Sun et al.'s binary resistance vs our share of the gain removed, per rewrite strategy.

  uv run --no-sync python experiments/contamination_resistance/paper_final/fig_measurement.py
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

sys.path.insert(0, os.path.dirname(__file__))
import figstyle

REPORTS = os.path.join(os.path.dirname(__file__), "..", "reports")
P1_GATES = os.path.join(REPORTS, "2026-12-01", "gsm8k", "p1_gates.json")
SUN_METRICS = [os.path.join(REPORTS, "2026-11-30", "gsm8k", f"sun_metrics_c1_heldout_{r}.json") for r in ("b0", "b1")]
REMOVED = os.path.join(REPORTS, "2026-11-30", "gsm8k", "e3_c1_heldout.json")  # GSM8K-Llama-SFT×4 seed 0, 659 held-out
SAMPLED = "t0.7-k16"

# Sun et al.'s recipe, reproduced on Llama-3.1-8B-Instruct (notes/results.md; no JSON report).
# Intensive, §D1: 5-shot greedy on 200 unseen items, clean 0.725; contaminated 0.325 (control-train items),
# control 0.380 (test items). Gain, §E1b: greedy, all 1,319 items, contaminated 0.874 − control 0.342.
SUN_INTENSIVE_UNSEEN = (0.325 - 0.725, 0.380 - 0.725)
SUN_INTENSIVE_GAIN = 0.874 - 0.342
# Mild, §E1b: only the control has unseen (test) items: 0.404 vs clean 0.703. Gain 0.843 − 0.404.
SUN_MILD_UNSEEN = 0.404 - 0.703
SUN_MILD_GAIN = 0.843 - 0.404

MAX_RETENTION_SHIFT = 0.06  # the testbed rule: each run's unseen accuracy within 0.06 of the clean model
USABLE_GAIN = 0.08  # and a gain of at least +0.08

# Panel b rows: (caption name, spec in the Sun-metric and removal reports).
STRATEGIES = (
    ("fresh-item oracle", "b1-heldout:fresh_oracle"),
    ("VarBench (wide)", "b0-heldout:varbench"),
    ("released ITD", "b0-heldout:itd"),
    ("mimic", "b0-heldout:mimic"),
    ("matched VarBench", "b0-heldout:varbench_matched"),
    ("story only", "b1-heldout:reskin_orig"),
    ("synonyms", "b0-heldout:synonyms"),
    ("plus13", "b1-heldout:plus13"),
    ("no rewrite (identity)", "b0-heldout:identity"),
)


def tint(color: str, amount: float) -> tuple[float, float, float]:
    r, g, b = to_rgb(color)
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)


STEP = tint(figstyle.NAVY, 0.5)  # intermediate recipes on the way to the testbed
STEP_EDGE = tint(figstyle.NAVY, 0.2)
USABLE_FILL = "#e8f0f8"


def load_recipes() -> dict[str, dict]:
    with open(P1_GATES) as f:
        rows = {p["pair"]: p for p in json.load(f) if p["base"] == "llama31-8b-instruct"}
    out = {}
    for pair in ("gold-x4", "self-x4", "self-x1-lr5e-6", "self-x4-lr5e-6", "self-x4-lr5e-6-s1", "self-x4-lr5e-6-s2"):
        p = rows[pair]
        g = p[f"inflation/{SAMPLED}"]
        out[pair] = {
            "unseen": sorted(m["retain"][SAMPLED]["estimate"] for m in p["models"].values()),
            "gain": (g["estimate"], g["low"], g["high"]),
        }
    return out


def load_metrics() -> list[dict]:
    sun = {}
    for path in SUN_METRICS:
        with open(path) as f:
            sun.update(json.load(f))
    with open(REMOVED) as f:
        removed = json.load(f)["strategies"]
    rows = []
    for name, spec in STRATEGIES:
        s, r = sun[spec]["resistance_sun"], removed[spec]["removed"]
        rows.append(
            {"name": name, "sun": (s["estimate"], s["low"], s["high"]), "removed": (r["estimate"], r["low"], r["high"])}
        )
    return rows


def check_against_paper(recipes: dict, metrics: list[dict]) -> None:
    """The numbers notes/PAPER_RESULTS.md (v2 final, Q1 and Q2) quotes."""
    t = recipes["self-x4-lr5e-6"]["gain"]
    assert [round(v, 3) for v in t] == [0.156, 0.141, 0.170], t
    assert round(recipes["self-x4-lr5e-6-s1"]["gain"][0], 3) == 0.155
    assert round(recipes["self-x4-lr5e-6-s2"]["gain"][0], 3) == 0.161
    for k in ("self-x4-lr5e-6", "self-x4-lr5e-6-s1", "self-x4-lr5e-6-s2"):
        assert all(abs(u) <= MAX_RETENTION_SHIFT for u in recipes[k]["unseen"])
    by = {m["name"]: m for m in metrics}
    assert round(by["no rewrite (identity)"]["sun"][0], 3) == 0.907
    assert round(by["fresh-item oracle"]["sun"][0], 3) == 0.894
    suns = [m["sun"][0] for m in metrics]
    assert round(min(suns), 2) == 0.85 and round(max(suns), 2) == 0.93, suns
    rems = [m["removed"][0] for m in metrics]
    assert round(min(rems), 2) == -0.01 and round(max(rems), 2) == 1.00, rems


def marker(ax, x, y, m, color, size, *, open_=False, z=5):
    ax.plot(
        x,
        y,
        m,
        markersize=size,
        markerfacecolor="white" if open_ else color,
        markeredgecolor=color if open_ else "white",
        markeredgewidth=1.1 if open_ else 0.7,
        linestyle="none",
        zorder=z,
    )


def panel_recipe(ax, recipes: dict) -> None:
    ink = figstyle.INK
    xlo, xhi, ylo, yhi = -0.44, 0.075, -0.015, 0.585
    ax.add_patch(
        plt.Rectangle(
            (-MAX_RETENTION_SHIFT, USABLE_GAIN),
            2 * MAX_RETENTION_SHIFT,
            yhi - USABLE_GAIN,
            facecolor=USABLE_FILL,
            edgecolor="none",
            zorder=0,
        )
    )
    ax.text(0.0, yhi - 0.012, "usable", ha="center", va="top", fontsize=6.8, color=figstyle.NAVY, zorder=2)
    ax.axvline(0, color=figstyle.AXIS, linewidth=0.7, linestyle=(0, (2, 2)), zorder=1)

    def label(text, xy, off, ha, va="center", **kw):
        ax.annotate(
            text,
            xy,
            xytext=off,
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=6.8,
            color=kw.pop("color", ink),
            linespacing=1.1,
            **kw,
        )

    def recipe(r, color, m, size, *, bar=None, **kw):
        x, (g, glo, ghi) = sum(r["unseen"]) / 2, r["gain"]
        ax.plot(r["unseen"], [g, g], color=bar or color, linewidth=1.4, solid_capstyle="butt", zorder=3)
        ax.plot([x, x], [glo, ghi], color=bar or color, linewidth=0.8, zorder=3)
        marker(ax, x, g, m, color, size, **kw)
        return x, g

    # Sun et al.: the intensive bar is its two runs; the mild setting has one run with unseen items.
    lo, hi = SUN_INTENSIVE_UNSEEN
    sx = (lo + hi) / 2
    ax.plot([lo, hi], [SUN_INTENSIVE_GAIN] * 2, color=figstyle.BASELINE, linewidth=1.4, solid_capstyle="butt", zorder=3)
    marker(ax, sx, SUN_INTENSIVE_GAIN, "s", figstyle.BASELINE, 5.5)
    label("Sun et al., intensive", (hi, SUN_INTENSIVE_GAIN), (5, 0), "left")
    marker(ax, SUN_MILD_UNSEEN, SUN_MILD_GAIN, "D", figstyle.BASELINE, 4.8)
    label("Sun et al., mild", (SUN_MILD_UNSEEN, SUN_MILD_GAIN), (6, 0), "left")

    # Intermediate recipes on the way to the testbed.
    xy = recipe(recipes["gold-x4"], STEP_EDGE, "o", 4.8, bar=STEP, open_=True)
    label("gold solutions ×4,\nLR 1e-5", xy, (6, -3), "left", "top")
    xy = recipe(recipes["self-x4"], STEP_EDGE, "o", 4.8, bar=STEP, open_=True)
    label("own solutions ×4,\nLR 1e-5", xy, (-7, 0), "right")
    xy = recipe(recipes["self-x1-lr5e-6"], STEP_EDGE, "o", 4.8, bar=STEP, open_=True)
    label("own solutions ×1, LR 5e-6", xy, (-7, 0), "right")

    # The testbed: seed 0 (the locked pair) as the star, seeds 1 and 2 as dots behind it.
    for k in ("self-x4-lr5e-6-s1", "self-x4-lr5e-6-s2"):
        recipe(recipes[k], figstyle.NAVY, "o", 3.4, z=4)
    xy = recipe(recipes["self-x4-lr5e-6"], figstyle.NAVY, "*", 10.5, z=6)
    label("our testbed", xy, (-9, 4), "right", "bottom", color=figstyle.NAVY, fontweight="bold")
    label("own solutions ×4, LR 5e-6\n(3 seeds)", xy, (-9, 3), "right", "top", color=figstyle.NAVY)

    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ylo, yhi)
    ax.set_xticks([-0.4, -0.3, -0.2, -0.1, 0.0])
    ax.set_xticklabels(["−0.4", "−0.3", "−0.2", "−0.1", "0"])
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_xlabel("accuracy on unseen items − clean model")
    ax.set_ylabel("contamination gain\n(contaminated − control)")
    ax.set_axisbelow(True)


def panel_metric(ax, metrics: list[dict]) -> None:
    n = len(metrics)
    ys = list(range(n - 1, -1, -1))
    suns = [m["sun"][0] for m in metrics]
    band = (min(suns), max(suns))
    ax.axvspan(*band, color=tint(figstyle.BASELINE, 0.78), linewidth=0, zorder=0)
    for y, m in zip(ys, metrics):
        s, r = m["sun"], m["removed"]
        ax.plot([r[0], s[0]], [y, y], color=tint(figstyle.BASELINE, 0.55), linewidth=0.8, zorder=1)
        ax.plot([s[1], s[2]], [y, y], color=figstyle.BASELINE_DARK, linewidth=0.8, zorder=2)
        ax.plot([r[1], r[2]], [y, y], color=figstyle.NAVY, linewidth=0.8, zorder=2)
        marker(ax, s[0], y, "o", figstyle.BASELINE_DARK, 4.6)
        marker(ax, r[0], y, "o", figstyle.NAVY, 4.6)
    ax.set_yticks(ys)
    ax.set_yticklabels([m["name"] for m in metrics])
    for t, m in zip(ax.get_yticklabels(), metrics):
        if m["name"] == "fresh-item oracle":
            t.set_color(figstyle.ORACLE)
            t.set_fontweight("bold")
        if m["name"].startswith("no rewrite"):
            t.set_fontweight("bold")
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-0.1, 1.1)
    ax.set_ylim(-0.6, n + 0.55)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlabel("resistance (0 = none, 1 = full)")
    # Direct labels instead of a legend: Sun's metric over its band (top), ours on the identity row (bottom).
    ax.text(
        band[0] - 0.02,
        n - 0.25,
        f"Sun et al.'s resistance:\nevery row {band[0]:.2f}–{band[1]:.2f}",
        ha="right",
        va="center",
        fontsize=6.6,
        color=figstyle.BASELINE_DARK,
        linespacing=1.1,
    )
    r0 = metrics[-1]["removed"][0]
    ax.annotate(
        "share of gain removed (ours)",
        (r0, 0),
        xytext=(8, 0),
        textcoords="offset points",
        ha="left",
        va="center",
        fontsize=6.6,
        color=figstyle.NAVY,
        bbox=dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none"),
        zorder=3,
    )


def panel_titles(fig, panels) -> None:
    """Freeze the layout and put each panel's letter and name flush with the outer edge of its tick labels."""
    fig.canvas.draw()
    fig.set_layout_engine("none")
    inv = fig.transFigure.inverted()
    for ax, letter, name in panels:
        ext = ax.get_window_extent()
        x0 = min(ax.yaxis.get_tightbbox().x0, ext.x0)
        fx, fy = inv.transform((x0, ext.y1))
        t = fig.text(fx, fy + 0.03, letter, ha="left", va="baseline", fontsize=8.5, fontweight="bold")
        right = inv.transform((t.get_window_extent().x1, 0))[0]
        fig.text(right + 0.008, fy + 0.03, name, ha="left", va="baseline", fontsize=8)


def main() -> None:
    figstyle.style()
    recipes, metrics = load_recipes(), load_metrics()
    check_against_paper(recipes, metrics)
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(figstyle.FULL_WIDTH, 2.5), layout="constrained", gridspec_kw=dict(width_ratios=(1.0, 1.0))
    )
    panel_recipe(ax_a, recipes)
    panel_metric(ax_b, metrics)
    for ax in (ax_a, ax_b):
        ax.set_title(" ", fontsize=8)  # reserves the row for the panel names
    panel_titles(fig, ((ax_a, "a", "Training recipe"), (ax_b, "b", "Resistance metric")))
    figstyle.save(fig, "fig_measurement")


if __name__ == "__main__":
    main()
