# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared matplotlib style for the v2 paper figures.

The look follows Setlur et al. (2024, arXiv:2410.08146): DejaVu Sans, centered panel titles, bold "(a)" panel
letters, light rounded legend frames, no top/right spines. Colours have one fixed role each across every figure:
coral is our method, blue is prior work, gray is a reference.
"""

import os

import matplotlib.pyplot as plt

OUT_DIR = os.path.join(os.path.dirname(__file__), "figures", "v2")

INK = "#222222"
MUTED = "#6b6b6b"

OURS = "#ee7b5f"  # our method
OURS_LIGHT = "#f6b9a8"  # our instruction with a weaker rewriter
PRIOR = "#5b9bd5"  # existing strategies / prior protocol
PRIOR_DARK = "#2f6aa8"
REFERENCE = "#a6a6a6"  # no rewrite, fresh items, other references
TEAL = "#3cb38a"

FULL_WIDTH = 7.2


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "normal",
            "axes.titlelocation": "center",
            "axes.titlepad": 8,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9,
            "legend.frameon": True,
            "legend.framealpha": 1.0,
            "legend.edgecolor": "#d9d9d9",
            "legend.fancybox": True,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "lines.linewidth": 1.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
            "hatch.color": "white",
            "hatch.linewidth": 1.0,
        }
    )


def panel_letter(ax: plt.Axes, letter: str, *, x: float = -0.14, y: float = -0.13) -> None:
    """Bold "(a)" at the lower left of the axes, as in the reference figures."""
    ax.text(x, y, f"({letter})", transform=ax.transAxes, ha="right", va="top", fontsize=11, fontweight="bold")


def save(fig: plt.Figure, name: str) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(os.path.join(OUT_DIR, f"{name}.pdf"))
    fig.savefig(os.path.join(OUT_DIR, f"{name}.png"), dpi=300)
