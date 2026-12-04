# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared matplotlib style for the final CS283 paper figures (ICLR look).

Every paper figure script imports this module so that fonts, colours and roles match across figures.
"""

import os

import matplotlib.pyplot as plt
from matplotlib import font_manager

FONT_DIR = "/usr/share/fonts/opentype/urw-base35"
OUT_DIR = os.path.join(os.path.dirname(__file__), "figures")

INK = "#1f2328"
MUTED = "#6b7280"
AXIS = (31 / 255, 35 / 255, 40 / 255, 0.45)
GRID = (31 / 255, 35 / 255, 40 / 255, 0.08)

# Fixed colour per role, identical in every figure.
METHOD = "#1f77b4"  # our method (strict prompt, Claude Opus 5.5 rewriter)
METHOD_LIGHT = "#8fbbe0"  # same prompt, Qwen3-14B rewriter
ANSWER_CHANGING = "#12a4a4"  # teal: prompts that change the answer (different-target, inverse)
ORACLE = "#2ca02c"  # green: fresh-item oracle (reference)
NAVY = "#13315c"  # a fourth role if needed
BASELINE = "#8a8f98"  # gray: published / handcrafted baselines, identity, Sun et al.
BASELINE_DARK = "#5b6068"

# Single column ~3.4 in, full width ~7.0 in (ICLR text width 5.5 in; use 5.5 for full-width figures).
FULL_WIDTH = 5.5
HALF_WIDTH = 2.7


def style() -> None:
    for name in ("NimbusSans-Regular.otf", "NimbusSans-Bold.otf"):
        path = os.path.join(FONT_DIR, name)
        if os.path.exists(path):
            font_manager.fontManager.addfont(path)
    plt.rcParams.update(
        {
            "font.family": ["Nimbus Sans", "DejaVu Sans"],
            "font.size": 8,
            "axes.titlesize": 8.5,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "legend.frameon": False,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": AXIS,
            "ytick.color": AXIS,
            "xtick.labelcolor": INK,
            "ytick.labelcolor": INK,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "lines.linewidth": 1.2,
            "lines.markersize": 5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
        }
    )


def save(fig: plt.Figure, name: str) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(os.path.join(OUT_DIR, f"{name}.pdf"))
    fig.savefig(os.path.join(OUT_DIR, f"{name}.png"), dpi=300)
