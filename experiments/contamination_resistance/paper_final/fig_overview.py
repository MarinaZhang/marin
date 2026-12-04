# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Figure 1 overview: contaminate the model, update the benchmark with GEPA, measure fidelity and resistance.

  uv run --no-sync python experiments/contamination_resistance/paper_final/fig_overview.py

The LLM and document icons are cropped from Sun et al. (2025), Figure 3, and are not redistributed here. Crop them
into assets/ as doc_original.png, doc_updated.png, llm_clean.png and llm_contaminated.png before running.
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, os.path.dirname(__file__))
import paperstyle as ps

HERE = os.path.dirname(__file__)
ASSETS = os.path.join(HERE, "assets")
OUT = os.path.join(HERE, "figures", "paper")

WIDTH, HEIGHT = 6.75, 2.45
FRAME = "#8496a6"
HEADER_FILL = "#e8eef3"
OURS_FILL = "#fde3da"
OURS_TEXT = "#b6492f"

PANEL_W, GAP = 2.1, 0.2
PANEL_X = [0.03 + i * (PANEL_W + GAP) for i in range(3)]
PANEL_BOTTOM, PANEL_TOP = 0.03, 2.3  # PANEL_TOP is the header's centre line
PAD = 0.14  # inner margin of every panel
BODY = 7.0
SMALL = 6.4


def icon(name: str) -> np.ndarray:
    path = os.path.join(ASSETS, f"{name}.png")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is missing; see this module's docstring for the icon files it needs")
    img = plt.imread(path).copy()
    img[img[..., :3].min(axis=2) > 0.93, 3] = 0.0
    return img


def place(ax, img, x, y, height):
    ax.add_artist(AnnotationBbox(OffsetImage(img, zoom=height * 72 / img.shape[0]), (x, y), frameon=False, pad=0))


def box(ax, x, y, w, h, *, fill, edge, lw=0.8, radius=0.05):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={radius}",
            facecolor=fill,
            edgecolor=edge,
            linewidth=lw,
            zorder=1,
        )
    )


def arrow(ax, start, end, color=ps.INK, lw=1.1, rad=0.0):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=8,
            color=color,
            linewidth=lw,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=0,
            shrinkB=0,
            zorder=2,
        )
    )


def text(ax, x, y, s, *, size=BODY, ha="center", **kw):
    ax.text(x, y, s, ha=ha, va="center", fontsize=size, color=kw.pop("color", ps.INK), zorder=3, **kw)


def panel(ax, i, title):
    x = PANEL_X[i]
    box(ax, x, PANEL_BOTTOM, PANEL_W, PANEL_TOP - PANEL_BOTTOM, fill="white", edge=FRAME, lw=0.9, radius=0.04)
    box(ax, x + 0.06, PANEL_TOP - 0.13, PANEL_W - 0.12, 0.26, fill=HEADER_FILL, edge=FRAME, radius=0.06)
    ax.text(
        x + 0.2,
        PANEL_TOP,
        str(i + 1),
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color="white",
        zorder=4,
        bbox=dict(boxstyle="circle,pad=0.2", facecolor="#4d6f86", edgecolor="none"),
    )
    text(ax, x + PANEL_W / 2 + 0.14, PANEL_TOP, title, size=7.5)
    return x


def contaminate(ax, clean, dirty):
    x = panel(ax, 0, "Contaminate the model")
    top, bottom = 1.9, 1.4
    cx, rx = x + PAD + 0.2, x + 0.98
    place(ax, clean, cx, (top + bottom) / 2, 0.36)
    text(ax, cx, (top + bottom) / 2 - 0.26, "Clean", size=SMALL)
    rows = (
        (top, dirty, "Contaminated", "Trained on half\nof the test set"),
        (bottom, clean, "Control", "Same recipe,\nother half"),
    )
    for y, img, name, detail in rows:
        place(ax, img, rx, y, 0.32)
        arrow(
            ax,
            (cx + 0.22, (top + bottom) / 2 + (0.06 if y == top else -0.06)),
            (rx - 0.21, y),
            rad=-0.2 if y == top else 0.2,
        )
        text(ax, rx + 0.2, y + 0.11, name, ha="left", fontweight="bold")
        text(ax, rx + 0.2, y - 0.07, detail, ha="left", size=5.9, color=ps.MUTED, linespacing=1.1)
    text(ax, x + PAD, 0.92, "Contamination procedures", ha="left", size=SMALL, fontweight="bold")
    types = ("Test Set SFT", "Paraphrased Test Set SFT", "Test Questions + Synthetic Answer SFT", "Distillation")
    for k, label in enumerate(types):
        text(ax, x + PAD + 0.04, 0.75 - 0.14 * k, f"•  {label}", ha="left", size=6.3)


def update(ax, doc, doc_new):
    x = panel(ax, 1, "Rewrite the benchmark")
    mid, dy = x + PANEL_W / 2, 1.78
    dl, dr = x + PAD + 0.18, x + PANEL_W - PAD - 0.18
    place(ax, doc, dl, dy, 0.34)
    place(ax, doc_new, dr, dy + 0.03, 0.4)
    text(ax, dl, dy - 0.27, "B", size=7.5, style="italic")
    text(ax, dr, dy - 0.27, "B′", size=7.5, style="italic")
    arrow(ax, (dl + 0.25, dy), (dr - 0.25, dy))
    text(ax, mid, dy + 0.13, "Rewriter LLM", size=SMALL)
    text(ax, mid, dy - 0.13, "+ Rewrite prompt", size=SMALL, color=OURS_TEXT, fontweight="bold")

    lx, ly, lw, lh = x + PAD, PANEL_BOTTOM + PAD, PANEL_W - 2 * PAD, 1.2
    arrow(ax, (mid, ly + lh), (mid, dy - 0.23), color=ps.OURS, lw=0.9)
    box(ax, lx, ly, lw, lh, fill=OURS_FILL, edge=ps.OURS, lw=0.9, radius=0.06)
    text(ax, mid, ly + lh - 0.14, "GEPA prompt optimization", size=6.8, fontweight="bold", color=OURS_TEXT)
    nw, nh = 0.7, 0.32
    left_x, right_x = lx + 0.11 + nw / 2, lx + lw - 0.11 - nw / 2
    upper_y, lower_y = ly + 0.73, ly + 0.22
    nodes = (
        ("Rewrite\nprompt", left_x, upper_y),
        ("Rewriter LLM\nrewrites B", right_x, upper_y),
        ("Score fidelity\n& resistance", right_x, lower_y),
        ("Reflection LM\nrevises prompt", left_x, lower_y),
    )
    for label, nx, ny in nodes:
        box(ax, nx - nw / 2, ny - nh / 2, nw, nh, fill="white", edge=ps.OURS, lw=0.7, radius=0.04)
        text(ax, nx, ny, label, size=6.1, linespacing=1.15)
    g = 0.03
    arrow(ax, (left_x + nw / 2 + g, upper_y), (right_x - nw / 2 - g, upper_y), color=ps.OURS)
    arrow(ax, (right_x, upper_y - nh / 2 - g), (right_x, lower_y + nh / 2 + g), color=ps.OURS)
    arrow(ax, (right_x - nw / 2 - g, lower_y), (left_x + nw / 2 + g, lower_y), color=ps.OURS)
    arrow(ax, (left_x, lower_y + nh / 2 + g), (left_x, upper_y - nh / 2 - g), color=ps.OURS)


def measure(ax, clean, dirty):
    x = panel(ax, 2, "Evaluate contamination metrics")
    left = x + PAD + 0.04
    rows = (1.88, 1.1, 0.6)
    text(ax, left, rows[0], "Contamination gain", ha="left", fontweight="bold")
    y = rows[0] - 0.26
    place(ax, dirty, left + 0.17, y, 0.26)
    text(ax, left + 0.42, y, "−", size=8)
    place(ax, clean, left + 0.67, y, 0.26)
    text(ax, left + 0.88, y, "On the half the\ncontaminated\nmodel saw", ha="left", size=5.9, linespacing=1.1)
    text(ax, left + 0.17, y - 0.2, "Contaminated", size=5.6, color=ps.MUTED)
    text(ax, left + 0.67, y - 0.2, "Control", size=5.6, color=ps.MUTED)
    text(ax, left, rows[1], "Resistance", ha="left", fontweight="bold")
    text(ax, left, rows[1] - 0.17, "Share of the gain removed on B′", ha="left", size=SMALL)
    text(ax, left, rows[2], "Fidelity", ha="left", fontweight="bold")
    text(ax, left, rows[2] - 0.17, "Per-question accuracy kept from B to B′", ha="left", size=SMALL)


def main() -> None:
    ps.style()
    fig = plt.figure(figsize=(WIDTH, HEIGHT))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, HEIGHT)
    ax.axis("off")
    clean, dirty = icon("llm_clean"), icon("llm_contaminated")
    contaminate(ax, clean, dirty)
    update(ax, icon("doc_original"), icon("doc_updated"))
    measure(ax, clean, dirty)
    for i in range(2):
        start = PANEL_X[i] + PANEL_W + 0.03
        arrow(ax, (start, 1.15), (start + GAP - 0.06, 1.15), color=FRAME, lw=1.6)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig0_overview.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    main()
