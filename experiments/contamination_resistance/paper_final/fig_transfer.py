# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fig. transfer: the method against the best guard-passing existing rewrite on every contaminated pair.

Every number is the Q9 table of notes/PAPER_RESULTS.md (v2 final). CIs that the table omits (the baselines' removal
on most rows) are read from the report files the table names under reports/2026-12-01/; each row cites its file.
"""

import sys
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

sys.path.insert(0, "experiments/contamination_resistance/paper_final")
import figstyle

figstyle.style()

Interval = tuple[float, float, float]  # estimate, CI low, CI high


@dataclass(frozen=True)
class Row:
    model: str
    channel: str
    seeds: str
    baseline_name: str
    method: Interval
    baseline: Interval
    diff: Interval
    matched: Interval | None = None
    matched_seeds: tuple[float, ...] = field(default_factory=tuple)
    mark: str = ""


@dataclass(frozen=True)
class Group:
    name: str
    rows: list[Row]


VALIDATED_ITD = "validated ITD"
RELEASED_ITD = "released ITD"
MIMIC = "mimic"
PARA_SHUFFLE = "paraphrase + shuffle"

# Footnote marks on row labels (explained in the caption).
FAILS_RETENTION = "†"
WEAK_GAIN = "‡"
SEED0_REMOVAL = "§"

GROUPS = [
    Group(
        "GSM8K",
        [
            # gsm8k/p3_pooled_heldout.md (validated ITD = itd!itd_solver 0.425; table 0.42 [0.33, 0.53]).
            Row(
                "Llama",
                "own solutions ×4",
                "0–2",
                VALIDATED_ITD,
                (0.628, 0.537, 0.729),
                (0.425, 0.329, 0.532),
                (0.203, 0.089, 0.323),
                matched=(0.149, 0.029, 0.271),
            ),
            # gsm8k/a2_d2_pooled_heldout.md.
            Row(
                "Llama",
                "leaked prompts ×4",
                "0–1",
                VALIDATED_ITD,
                (0.629, 0.524, 0.722),
                (0.387, 0.284, 0.482),
                (0.242, 0.121, 0.360),
                matched=(0.223, 0.084, 0.352),
            ),
            # gsm8k/a1_c5_pooled_heldout.md; matched a1_c5_pooled_both_valid_claude_itd.md.
            Row(
                "Llama",
                "paraphrase ×4",
                "0–1",
                VALIDATED_ITD,
                (0.574, 0.461, 0.690),
                (0.390, 0.283, 0.495),
                (0.184, 0.031, 0.330),
                matched=(0.145, -0.017, 0.300),
                mark=FAILS_RETENTION,
            ),
            # gsm8k/a4_marin_pooled_heldout.md (released ITD passes the guard on Marin-8B). The table gives the
            # matched difference only against validated ITD, so no matched marker against released ITD.
            Row(
                "Marin-8B",
                "own solutions ×4",
                "0–1",
                RELEASED_ITD,
                (0.886, 0.780, 0.990),
                (0.780, 0.637, 0.891),
                (0.107, -0.038, 0.270),
                mark=WEAK_GAIN,
            ),
            # gsm8k/a6_mleak_pooled_heldout.md.
            Row(
                "Marin-8B",
                "leaked prompts ×4",
                "0–1",
                RELEASED_ITD,
                (0.748, 0.641, 0.851),
                (0.567, 0.438, 0.693),
                (0.181, 0.035, 0.329),
                mark=WEAK_GAIN,
            ),
        ],
    ),
    Group(
        "MATH-500",
        [
            # math/pooled/llama_sft4_s012.md; matched per seed (no pooled value) math/matched/*_m_strict_claude.md.
            Row(
                "Llama",
                "own solutions ×4",
                "0–2",
                MIMIC,
                (0.507, 0.452, 0.560),
                (0.472, 0.399, 0.540),
                (0.034, -0.050, 0.121),
                matched_seeds=(-0.253, -0.161, -0.242),
            ),
            # math/pooled/llama_leak4_s01.md.
            Row(
                "Llama",
                "leaked prompts ×4",
                "0–1",
                MIMIC,
                (0.301, 0.207, 0.386),
                (0.523, 0.398, 0.635),
                (-0.222, -0.354, -0.094),
                matched_seeds=(-0.438, -0.353),
            ),
            # math/pooled/llama_para4_s01.md; the table gives the matched difference for seed 0 only.
            Row(
                "Llama",
                "paraphrase ×4",
                "0–1",
                MIMIC,
                (0.486, 0.413, 0.559),
                (0.531, 0.447, 0.627),
                (-0.046, -0.169, 0.072),
                matched_seeds=(-0.269,),
            ),
        ],
    ),
    Group(
        "MMLU-Pro",
        [
            # mmlu/p1_mmlu_p1s1_mmlu_p1s2_mmlu_pooled_p3c_report700.md (both rewrites also shuffle the options).
            Row(
                "Llama",
                "own solutions ×4",
                "0–2",
                PARA_SHUFFLE,
                (0.467, 0.421, 0.515),
                (0.423, 0.382, 0.464),
                (0.044, 0.007, 0.081),
                matched=(0.059, -0.007, 0.128),
            ),
            # mmlu/d2_mmlu_d2s1_mmlu_d2s2_mmlu_pooled_p3c_report700.md.
            Row(
                "Llama",
                "leaked prompts ×4",
                "0–2",
                PARA_SHUFFLE,
                (0.373, 0.301, 0.445),
                (0.299, 0.226, 0.367),
                (0.074, 0.017, 0.130),
                matched=(0.062, -0.016, 0.130),
            ),
            # Removal: seed 0, as in the table (mmlu/po_mmlu_r2_method_p3c_report700.md, fallback_shuffle rows).
            # Difference and matched: seeds 0-1 pooled (mmlu/po_mmlu_r2_pos1_mmlu_pooled_p3c_report700.md).
            Row(
                "OLMo-3",
                "own solutions ×4",
                "0–1",
                PARA_SHUFFLE,
                (0.554, 0.450, 0.653),
                (0.538, 0.439, 0.640),
                (0.021, -0.060, 0.095),
                matched=(-0.005, -0.167, 0.157),
                mark=SEED0_REMOVAL,
            ),
        ],
    ),
]


class Verdict:
    BEATS = "beats"
    TIE = "tie"
    LOSES = "loses"


def verdict(diff: Interval) -> str:
    _, lo, hi = diff
    if lo > 0:
        return Verdict.BEATS
    if hi < 0:
        return Verdict.LOSES
    return Verdict.TIE


VERDICT_COLOR = {Verdict.BEATS: figstyle.METHOD, Verdict.TIE: figstyle.MUTED, Verdict.LOSES: figstyle.INK}

ROW_STEP = 1.0
HEADER_STEP = 0.95
GROUP_GAP = 0.45
OFFSET = 0.19  # method above, baseline (or matched) below the row centre
CI_LW = 1.15
DOT = 4.6


def layout() -> tuple[list[tuple[float, Row]], list[tuple[float, Group]], float]:
    rows, headers = [], []
    y = 0.0
    for i, g in enumerate(GROUPS):
        if i:
            y += GROUP_GAP
        headers.append((y, g))
        y += HEADER_STEP
        for r in g.rows:
            rows.append((y, r))
            y += ROW_STEP
    return rows, headers, y - ROW_STEP


def interval(
    ax, iv: Interval, y: float, color: str, filled: bool = True, size: float = DOT, lw: float = CI_LW, alpha: float = 1.0
) -> None:
    ax.plot([iv[1], iv[2]], [y, y], color=color, lw=lw, alpha=alpha, solid_capstyle="round", zorder=2)
    if filled:
        ax.plot(iv[0], y, "o", ms=size, color=color, mec="white", mew=0.7, zorder=3)
    else:
        ax.plot(iv[0], y, "o", ms=size, mfc="white", mec=color, mew=1.0, zorder=3)


def main() -> None:
    rows, headers, y_last = layout()

    fig = plt.figure(figsize=(figstyle.FULL_WIDTH, 3.6))
    x_model, x_channel = 0.006, 0.095
    left, gap, width_a = 0.318, 0.04, 0.315
    right_edge = 0.925
    width_b = right_edge - left - gap - width_a
    bottom, top = 0.16, 0.935
    ax_a = fig.add_axes((left, bottom, width_a, top - bottom))
    ax_b = fig.add_axes((left + width_a + gap, bottom, width_b, top - bottom), sharey=ax_a)

    for ax in (ax_a, ax_b):
        ax.set_ylim(y_last + 0.55, -0.55)
        ax.tick_params(axis="y", length=0, labelleft=False)
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
        ax.set_facecolor("none")  # let the full-row band show through

    trans_a = ax_a.get_yaxis_transform()  # x in axes fraction, y in data
    to_fig = fig.transFigure.inverted()

    def fig_y(y: float) -> float:
        return to_fig.transform(ax_a.transData.transform((0, y)))[1]

    previous_baseline = None
    for y, r in rows:
        interval(ax_a, r.method, y - OFFSET, figstyle.METHOD)
        interval(ax_a, r.baseline, y + OFFSET, figstyle.BASELINE)
        if r.baseline_name != previous_baseline:
            # Name the baseline once per run of rows, on whichever side of its CI has room.
            right_side = r.baseline[2] < 0.75
            ax_a.annotate(
                r.baseline_name,
                xy=(r.baseline[2] if right_side else r.baseline[1], y + OFFSET),
                xytext=(4 if right_side else -4, -0.3),
                textcoords="offset points",
                ha="left" if right_side else "right",
                va="center",
                fontsize=6.5,
                color=figstyle.BASELINE_DARK,
                style="italic",
            )
            previous_baseline = r.baseline_name

        interval(ax_b, r.diff, y - OFFSET, figstyle.METHOD)
        if r.matched is not None:
            interval(ax_b, r.matched, y + OFFSET, figstyle.METHOD, filled=False, size=4.0, lw=0.8, alpha=0.55)
        for v in r.matched_seeds:
            ax_b.plot(v, y + OFFSET, "o", ms=2.9, mfc="white", mec=figstyle.METHOD, mew=0.8, zorder=3)

        fy = fig_y(y)
        fig.text(x_model, fy, r.model, ha="left", va="center", fontsize=7)
        fig.text(x_channel, fy, r.channel + r.mark, ha="left", va="center", fontsize=7)
        ax_a.text(-0.025, y, r.seeds, transform=trans_a, ha="right", va="center", fontsize=6.5, color=figstyle.MUTED)

        v = verdict(r.diff)
        if v == Verdict.LOSES:
            # Faint band across the whole table row, labels to verdict.
            y_lo, y_hi = fig_y(y + 0.5), fig_y(y - 0.5)
            fig.add_artist(
                Rectangle(
                    (0.0, y_lo),
                    1.0,
                    y_hi - y_lo,
                    transform=fig.transFigure,
                    color=figstyle.INK,
                    alpha=0.05,
                    lw=0,
                    zorder=-1,
                )
            )
        ax_b.text(
            1.03,
            y - OFFSET,
            v,
            transform=ax_b.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=7,
            color=VERDICT_COLOR[v],
            fontweight="normal" if v == Verdict.TIE else "bold",
        )

    for i, (y, g) in enumerate(headers):
        fig.text(x_model, fig_y(y), g.name, ha="left", va="center", fontsize=7.5, fontweight="bold")
        if i:
            sep = y - GROUP_GAP / 2 - 0.3
            for ax in (ax_a, ax_b):
                ax.axhline(sep, color=figstyle.AXIS, lw=0.5, zorder=0)
            fig.add_artist(Line2D([x_model, left - 0.005], [fig_y(sep)] * 2, color=figstyle.AXIS, lw=0.5))

    # Column headers on the first group's header row.
    y0 = headers[0][0]
    ax_a.text(-0.025, y0, "seeds", transform=trans_a, ha="right", va="center", fontsize=6.5, color=figstyle.MUTED)
    ax_b.text(
        1.03,
        y0,
        "verdict",
        transform=ax_b.get_yaxis_transform(),
        ha="left",
        va="center",
        fontsize=6.5,
        color=figstyle.MUTED,
    )

    ax_a.set_xlim(0.15, 1.03)
    ax_a.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_xticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"])
    ax_a.set_xlabel("share of the gain removed")
    ax_b.set_xlim(-0.48, 0.40)
    ax_b.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4])
    ax_b.set_xticklabels(["−0.4", "−0.2", "0", "+0.2", "+0.4"])
    ax_b.axvline(0, color=figstyle.INK, lw=0.75, alpha=0.6, zorder=1)
    ax_b.set_xlabel("method − baseline, share removed")

    bx = left + width_a + gap
    title_y = 0.995
    for x, letter, name in ((left, "a", "Gain removed"), (bx, "b", "Paired difference")):
        fig.text(x - 0.004, title_y, letter, fontweight="bold", fontsize=8.5, va="top", ha="left")
        fig.text(x + 0.018, title_y, name, fontweight="bold", fontsize=8, va="top", ha="left")

    # Legend handles: a marker on a short solid CI bar, drawn like the data (no white edge, so no gap).
    handles = [
        Line2D([], [], color=figstyle.METHOD, marker="o", mew=0, lw=CI_LW, ms=DOT, label="our method"),
        Line2D(
            [], [], color=figstyle.BASELINE, marker="o", mew=0, lw=CI_LW, ms=DOT, label="best guard-passing baseline"
        ),
        Line2D([], [], color=figstyle.METHOD, marker="o", mew=0, lw=CI_LW, ms=DOT, label="difference, end to end"),
        Line2D([], [], color=figstyle.METHOD, marker="o", mfc="white", mew=1.0, lw=0.8, ms=4.0, label="matched items"),
        Line2D(
            [], [], ls="none", marker="o", mfc="white", mec=figstyle.METHOD, mew=0.8, ms=2.9, label="matched, per seed"
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=len(handles),
        fontsize=6.5,
        handlelength=1.6,
        columnspacing=1.3,
        handletextpad=0.4,
        borderaxespad=0,
        borderpad=0,
    )

    figstyle.save(fig, "fig_transfer")


if __name__ == "__main__":
    main()
