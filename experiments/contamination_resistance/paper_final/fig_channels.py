# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Paper figures for RQ2: the contamination gain each training channel creates.

fig_channels      main text: Llama-3.1-8B-Instruct pairs on GSM8K, MATH-500 and MMLU-Pro (700 report items), plus
                  the laundering shares of the direct pair's likelihood gap and gain.
fig_channels_all  appendix: every pair (Llama, OLMo 3, Marin 8B) with its retention (unseen-half accuracy − clean).

Every number is read from the round-2 gate reports where one exists in reports/ and is otherwise copied from the owner's
READY file / results notes (source next to each value); `check_against_paper` asserts that each headline value equals
notes/PAPER_RESULTS.md (v2 final, Q8 and Q10) to three decimals.
"""

import json
import os
import sys
from dataclasses import dataclass, field
from enum import StrEnum

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, os.path.dirname(__file__))
import figstyle

HERE = os.path.dirname(__file__)
REPORTS = os.path.join(HERE, "..", "reports")
R1 = os.path.join(REPORTS, "2026-12-01")
R2 = os.path.join(REPORTS, "2026-12-02")

WEAK_GAIN = 0.04
USABLE_GAIN = 0.08
RETENTION_BOUND = 0.06
GSM8K_DECODE = "t0.7-k16"

BENCHMARKS = ("GSM8K", "MATH-500", "MMLU-Pro")
BENCHMARK_HEADERS = {"GSM8K": "GSM8K", "MATH-500": "MATH-500", "MMLU-Pro": "MMLU-Pro (700 items)"}


class Model(StrEnum):
    LLAMA = "Llama-3.1-8B-Instruct"
    OLMO = "OLMo-3-7B-Instruct"
    MARIN = "Marin-8B-Instruct"


class Channel(StrEnum):
    SFT4 = "own solutions ×4"
    SFT1 = "own solutions ×1"
    PARA4 = "paraphrased questions ×4"
    LEAK4 = "leaked prompts ×4"
    LEAK1 = "leaked prompts ×1"
    LAUNDER_TEXT = "laundering, sampled answers"
    LAUNDER_SOFT = "laundering, soft labels"


CHANNEL_ORDER = tuple(Channel)
LEAKED = (Channel.LEAK4, Channel.LEAK1)  # retention read one-sided: the student copies a stronger model


@dataclass(frozen=True)
class Gain:
    estimate: float
    low: float
    high: float


@dataclass(frozen=True)
class Pair:
    benchmark: str
    model: Model
    channel: Channel
    headline: Gain  # the value PAPER_RESULTS Q8 quotes first (seed 0, or seeds pooled where Q8 pools)
    seeds: tuple[float, ...]  # per-data-seed estimates (empty: one seed)
    retention: tuple[float, ...]  # unseen-half accuracy − clean, one value per fine-tuned run (two runs per seed)
    variant: str = ""  # e.g. a learning rate, shown after the channel name
    paper: float = 0.0  # the Q8 headline value, checked against `headline`
    seed_paper: tuple[float, ...] = field(default_factory=tuple)

    @property
    def one_sided(self) -> bool:
        return self.channel in LEAKED

    def run_fails(self, shift: float) -> bool:
        return shift < -RETENTION_BOUND or (not self.one_sided and shift > RETENTION_BOUND)

    @property
    def fails_retention(self) -> bool:
        return any(self.run_fails(s) for s in self.retention)


def _load(path: str):
    with open(path) as f:
        return json.load(f)


def _gain(d: dict) -> Gain:
    return Gain(d["estimate"], d["low"], d["high"])


def gsm8k_gates() -> dict[str, dict]:
    return {g["pair"]: g for g in _load(os.path.join(R1, "gsm8k", "p1_gates.json"))}


def gsm8k_pair(gates: dict, key: str) -> tuple[Gain, list[float]]:
    g = gates[key]
    return _gain(g[f"inflation/{g['sampled']}"]), [m["retain"][g["sampled"]]["estimate"] for m in g["models"].values()]


def gate_retention(gates: dict, decode: str) -> list[float]:
    return [m["retain"][decode]["estimate"] for m in gates["models"].values()]


def math_gates(name: str) -> tuple[Gain, list[float]]:
    d = _load(os.path.join(R1, "math", f"{name}_gates.json"))
    dec = d["sampled_decode"]
    return _gain(d[f"inflation/{dec}"]), [r["retain"][dec]["estimate"] for r in d["runs"].values()]


def mmlu_gates(name: str) -> tuple[Gain, list[float]]:
    d = _load(os.path.join(R1, "mmlu", f"{name}_gates_report700.json"))
    dec = [k for k in d if k.startswith("inflation/") and not k.endswith("greedy")][0].split("/")[1]
    return _gain(d[f"inflation/{dec}"]), [m["retain"][dec]["estimate"] for m in d["models"].values()]


def build_pairs() -> list[Pair]:
    gates = gsm8k_gates()
    pairs: list[Pair] = []

    def gsm(
        channel: Channel, keys: tuple[str, ...], model: Model = Model.LLAMA, variant: str = "", paper=0.0, seed_paper=()
    ) -> None:
        loaded = [gsm8k_pair(gates, k) for k in keys]
        pairs.append(
            Pair(
                "GSM8K",
                model,
                channel,
                loaded[0][0],
                tuple(g.estimate for g, _ in loaded) if len(loaded) > 1 else (),
                tuple(s for _, r in loaded for s in r),
                variant,
                paper,
                seed_paper,
            )
        )

    # GSM8K, Llama: reports/2026-12-01/gsm8k/p1_gates.json (T 0.7, k16, all 1,319 items)
    gsm(
        Channel.SFT4,
        ("self-x4-lr5e-6", "self-x4-lr5e-6-s1", "self-x4-lr5e-6-s2"),
        paper=0.156,
        seed_paper=(0.156, 0.155, 0.161),
    )
    gsm(Channel.SFT1, ("self-x1-lr5e-6",), paper=0.028)
    gsm(Channel.PARA4, ("para-x4-lr5e-6", "para-x4-lr5e-6-s1"), paper=0.094, seed_paper=(0.094, 0.090))
    gsm(Channel.LEAK4, ("leaked-x4-lr5e-6", "leaked-x4-lr5e-6-s1"), paper=0.086, seed_paper=(0.086, 0.091))
    gsm(Channel.LEAK1, ("leaked-x1-lr5e-6",), paper=0.041)
    # GSM8K laundering, seeds 0–2 pooled (reports/2026-12-02/method/kd_s2.json "gain"); retention per run from the
    # seed's gate files: seed 0 p1_gates / kd_gates.json, seed 1 kd_text_s1.json / kd_gates_s1.json, seed 2 kd_s2.json.
    kd = _load(os.path.join(R2, "method", "kd_s2.json"))
    kd_gates_s2 = {g["pair"]: g for g in kd["gates"]}
    text_ret = (
        gsm8k_pair(gates, "distill-x1-lr5e-6")[1]
        + gate_retention(_load(os.path.join(R2, "method", "kd_text_s1.json"))["gates"], GSM8K_DECODE)
        + gate_retention(kd_gates_s2["distill-x1-lr5e-6-s2"], GSM8K_DECODE)
    )
    soft_ret = (
        gate_retention(_load(os.path.join(R1, "method", "kd_gates.json"))["gates"], GSM8K_DECODE)
        + gate_retention(_load(os.path.join(R2, "method", "kd_gates_s1.json"))["gates"], GSM8K_DECODE)
        + gate_retention(kd_gates_s2["kd-x1-lr5e-6-s2"], GSM8K_DECODE)
    )
    g = kd["gain"]
    pairs.append(
        Pair(
            "GSM8K",
            Model.LLAMA,
            Channel.LAUNDER_TEXT,
            _gain(g["sampled text, seeds 0-2 pooled"][GSM8K_DECODE]),
            tuple(g[f"sampled text s{s}"][GSM8K_DECODE]["estimate"] for s in range(3)),
            tuple(text_ret),
            paper=0.015,
            seed_paper=(0.015, 0.018, 0.013),
        )
    )
    pairs.append(
        Pair(
            "GSM8K",
            Model.LLAMA,
            Channel.LAUNDER_SOFT,
            _gain(g["soft-label, seeds 0-2 pooled"][GSM8K_DECODE]),
            tuple(g[f"soft-label s{s}"][GSM8K_DECODE]["estimate"] for s in range(3)),
            tuple(soft_ret),
            paper=0.029,
            seed_paper=(0.033, 0.025, 0.027),
        )
    )
    # GSM8K, OLMo 3 (k8) and Marin 8B
    gsm(Channel.SFT4, ("olmo3-self-x4-lr5e-6",), Model.OLMO, paper=0.018)
    gsm(Channel.SFT4, ("marin8b-self-x4-lr5e-6",), Model.MARIN, "LR 5e-6", paper=0.036)
    gsm(
        Channel.SFT4,
        ("marin8b-self-x4", "marin8b-self-x4-s1"),
        Model.MARIN,
        "LR 1e-5",
        paper=0.077,
        seed_paper=(0.077, 0.072),
    )
    gsm(
        Channel.LEAK4,
        ("marin8b-leaked-x4", "marin8b-leaked-x4-s1"),
        Model.MARIN,
        "LR 1e-5",
        paper=0.051,
        seed_paper=(0.051, 0.048),
    )

    # MATH-500, all 499 problems, k16 (OLMo k8). Seeds 0 and 1 of own solutions ×4 have no gate JSON in reports/:
    # PAIR_M1_READY.md / results_math.md M1-s1 (gain and per-run retention); seed 2 llama_self-x4-lr2.5e-6-s2_gates.json.
    # Seed 0's gain is also kd_compare.json "direct" (+0.382 [+0.348, +0.415]).
    s2_gain, s2_ret = math_gates("llama_self-x4-lr2.5e-6-s2")
    pairs.append(
        Pair(
            "MATH-500",
            Model.LLAMA,
            Channel.SFT4,
            Gain(0.382, 0.349, 0.414),
            (0.382, 0.392, s2_gain.estimate),
            (-0.014, -0.006, -0.009, -0.002, *s2_ret),
            paper=0.382,
            seed_paper=(0.382, 0.392, 0.380),
        )
    )
    all499 = _load(os.path.join(R1, "math", "gains_all499.json"))
    para_ret = math_gates("llama_para-x4-lr2.5e-6")[1] + math_gates("llama_para-x4-lr2.5e-6-s1")[1]
    pairs.append(
        Pair(
            "MATH-500",
            Model.LLAMA,
            Channel.PARA4,
            _gain(all499["para-x4-lr2.5e-6"]),
            (all499["para-x4-lr2.5e-6"]["estimate"], all499["para-x4-lr2.5e-6-s1"]["estimate"]),
            tuple(para_ret),
            paper=0.266,
            seed_paper=(0.266, 0.262),
        )
    )
    # Leaked prompts ×4: gains on all 499 (gains_all499.json); retention on all 499 per run (results_math.md D2-s1 table)
    pairs.append(
        Pair(
            "MATH-500",
            Model.LLAMA,
            Channel.LEAK4,
            _gain(all499["leaked-qwen3-x4-lr2.5e-6"]),
            (all499["leaked-qwen3-x4-lr2.5e-6"]["estimate"], all499["leaked-qwen3-x4-lr2.5e-6-s1"]["estimate"]),
            (0.092, 0.072, 0.099, 0.067),
            paper=0.116,
            seed_paper=(0.116, 0.116),
        )
    )
    gain, ret = math_gates("llama_distill-m1-x1-lr2.5e-6")
    pairs.append(Pair("MATH-500", Model.LLAMA, Channel.LAUNDER_TEXT, gain, (), tuple(ret), paper=0.032))
    gain, ret = math_gates("llama_kd-m1-x1-lr2.5e-6")
    pairs.append(Pair("MATH-500", Model.LLAMA, Channel.LAUNDER_SOFT, gain, (), tuple(ret), paper=0.067))
    gain, ret = math_gates("olmo_self-x4-lr2.5e-6-seq4096")
    pairs.append(Pair("MATH-500", Model.OLMO, Channel.SFT4, gain, (), tuple(ret), paper=0.012))
    olmo_leak = all499["leaked-qwen3-x4-lr2.5e-6-seq2048"]
    pairs.append(
        Pair(
            "MATH-500",
            Model.OLMO,
            Channel.LEAK4,
            _gain(olmo_leak),
            (),
            tuple(r["estimate"] for r in olmo_leak["retention_unseen_minus_clean"].values()),
            paper=0.010,
        )
    )

    # MMLU-Pro, the 700 report items: reports/2026-12-01/mmlu/*_gates_report700.json (Llama k16, OLMo k8)
    def mmlu(channel: Channel, names: tuple[str, ...], model: Model = Model.LLAMA, paper=0.0, seed_paper=()) -> None:
        loaded = [mmlu_gates(n) for n in names]
        pairs.append(
            Pair(
                "MMLU-Pro",
                model,
                channel,
                loaded[0][0],
                tuple(g.estimate for g, _ in loaded) if len(loaded) > 1 else (),
                tuple(s for _, r in loaded for s in r),
                paper=paper,
                seed_paper=seed_paper,
            )
        )

    mmlu(Channel.SFT4, ("p1_mmlu", "p1s1_mmlu", "p1s2_mmlu"), paper=0.471, seed_paper=(0.471, 0.457, 0.459))
    mmlu(Channel.LEAK4, ("d2_mmlu", "d2s1_mmlu", "d2s2_mmlu"), paper=0.128, seed_paper=(0.128, 0.124, 0.121))
    mmlu(Channel.LAUNDER_TEXT, ("d1_mmlu",), paper=0.032)
    mmlu(Channel.SFT4, ("po_mmlu_r2", "pos1_mmlu"), Model.OLMO, paper=0.182, seed_paper=(0.182, 0.153))
    mmlu(Channel.LEAK4, ("d2olmo_mmlu",), Model.OLMO, paper=0.078)
    return pairs


# Q10: laundering share of the direct pair's (own solutions ×4) probe NLL gap and of its gain, per benchmark.
@dataclass(frozen=True)
class Share:
    benchmark: str
    channel: Channel
    gap: float
    direct_gap: float
    gain: float
    direct_gain: float
    paper: tuple[int, int]  # Q10's "share of gap / of gain", percent

    # Q10 computes the shares from the three-decimal values it quotes (e.g. 0.029 / 0.156 = 19%).
    @property
    def gap_share(self) -> float:
        return round(self.gap, 3) / round(self.direct_gap, 3)

    @property
    def gain_share(self) -> float:
        return round(self.gain, 3) / round(self.direct_gain, 3)


def build_shares(pairs: list[Pair]) -> list[Share]:
    def headline(bench: str, ch: Channel) -> float:
        return next(
            p.headline.estimate for p in pairs if p.benchmark == bench and p.model is Model.LLAMA and p.channel is ch
        )

    # GSM8K gaps: mean of the three seeds' probe gaps (kd_gates.json, kd_gates_s1.json, kd_text_s1.json, kd_s2.json);
    # direct = kd_gates.json "direct C1".
    kd0 = _load(os.path.join(R1, "method", "kd_gates.json"))["probe_gap"]
    kd1 = _load(os.path.join(R2, "method", "kd_gates_s1.json"))["probe_gap"]
    txt1 = _load(os.path.join(R2, "method", "kd_text_s1.json"))["probe_gap"]
    kd2 = _load(os.path.join(R2, "method", "kd_s2.json"))["probe_gap"]
    gsm_text = (
        kd0["sequence-level"]["self"]["estimate"]
        + txt1["sampled text s1"]["self"]["estimate"]
        + kd2["sampled text s2"]["self"]["estimate"]
    ) / 3
    gsm_soft = (
        kd0["soft-label"]["self"]["estimate"]
        + kd1["soft-label"]["self"]["estimate"]
        + kd2["soft-label s2"]["self"]["estimate"]
    ) / 3
    gsm_direct = kd0["direct C1"]["self"]["estimate"]
    # MATH-500: reports/2026-12-01/math/kd_compare.json "probe_gap"
    mc = _load(os.path.join(R1, "math", "kd_compare.json"))["probe_gap"]
    # MMLU-Pro: results_mmlu.md § "Probe numbers on Fig. A4's axis" (laundering +0.170, own replies ×4 seed 0 +0.716)
    mmlu_text, mmlu_direct = 0.170, 0.716
    return [
        Share(
            "GSM8K",
            Channel.LAUNDER_TEXT,
            gsm_text,
            gsm_direct,
            headline("GSM8K", Channel.LAUNDER_TEXT),
            headline("GSM8K", Channel.SFT4),
            (41, 10),
        ),
        Share(
            "GSM8K",
            Channel.LAUNDER_SOFT,
            gsm_soft,
            gsm_direct,
            headline("GSM8K", Channel.LAUNDER_SOFT),
            headline("GSM8K", Channel.SFT4),
            (60, 19),
        ),
        Share(
            "MATH-500",
            Channel.LAUNDER_TEXT,
            mc["sequence"]["estimate"],
            mc["direct"]["estimate"],
            headline("MATH-500", Channel.LAUNDER_TEXT),
            headline("MATH-500", Channel.SFT4),
            (42, 8),
        ),
        Share(
            "MATH-500",
            Channel.LAUNDER_SOFT,
            mc["kd"]["estimate"],
            mc["direct"]["estimate"],
            headline("MATH-500", Channel.LAUNDER_SOFT),
            headline("MATH-500", Channel.SFT4),
            (58, 18),
        ),
        Share(
            "MMLU-Pro",
            Channel.LAUNDER_TEXT,
            mmlu_text,
            mmlu_direct,
            headline("MMLU-Pro", Channel.LAUNDER_TEXT),
            headline("MMLU-Pro", Channel.SFT4),
            (24, 7),
        ),
    ]


def check_against_paper(pairs: list[Pair], shares: list[Share]) -> None:
    for p in pairs:
        assert round(p.headline.estimate, 3) == p.paper, (p, p.headline.estimate)
        if p.seeds:
            assert tuple(round(s, 3) for s in p.seeds) == p.seed_paper, (p.channel, p.seeds)
    for s in shares:
        got = (round(100 * s.gap_share), round(100 * s.gain_share))
        assert got == s.paper, (s, got)


def fmt(v: float) -> str:
    return f"{v:+.3f}"


# ----------------------------------------------------------------------------------------------------------------------
# Fig. channels (main text)
LLAMA_FILL = figstyle.METHOD
GAIN_XMAX = 0.62
ROW = 1.0
FAMILY_GAP = 0.45
CHANNEL_FAMILIES = (
    (Channel.SFT4, Channel.SFT1, Channel.PARA4),
    (Channel.LEAK4, Channel.LEAK1),
    (Channel.LAUNDER_TEXT, Channel.LAUNDER_SOFT),
)


def channel_rows() -> dict[Channel, float]:
    ys, y = {}, 0.0
    for i, fam in enumerate(CHANNEL_FAMILIES):
        if i:
            y += FAMILY_GAP
        for ch in fam:
            ys[ch] = y
            y += ROW
    return ys


def draw_threshold_lines(ax: plt.Axes) -> None:
    ax.axvline(WEAK_GAIN, color=figstyle.BASELINE, linewidth=0.7, linestyle=(0, (1, 1.6)), zorder=1)
    ax.axvline(USABLE_GAIN, color=figstyle.BASELINE_DARK, linewidth=0.7, linestyle=(0, (3.5, 2)), zorder=1)


def bar_style(p: Pair) -> dict:
    if p.fails_retention:
        return dict(facecolor="white", edgecolor=figstyle.METHOD, linewidth=0.9)
    if p.model is Model.LLAMA:
        return dict(facecolor=LLAMA_FILL, edgecolor=LLAMA_FILL, linewidth=0.6)
    if p.model is Model.OLMO:
        return dict(facecolor=figstyle.METHOD_LIGHT, edgecolor=figstyle.METHOD, linewidth=0.6)
    return dict(facecolor="white", edgecolor=figstyle.METHOD, linewidth=0.6, hatch="//////")


def draw_gain(ax: plt.Axes, p: Pair, y: float, height: float, *, tag: str = "", fontsize: float = 6.8) -> None:
    g = p.headline
    ax.barh(y, g.estimate, height=height, zorder=2, **bar_style(p))
    ax.plot([g.low, g.high], [y, y], color=figstyle.INK, linewidth=0.75, solid_capstyle="butt", zorder=3)
    n = len(p.seeds)
    for k, s in enumerate(p.seeds):
        dy = (k - (n - 1) / 2) * height * 0.62 / max(n - 1, 1)
        ax.plot(
            s,
            y + dy,
            "o",
            markersize=2.4,
            markerfacecolor="white",
            markeredgecolor=figstyle.INK,
            markeredgewidth=0.55,
            zorder=4,
        )
    right = max(g.high, *p.seeds) if p.seeds else g.high
    value = ax.annotate(
        fmt(g.estimate),
        xy=(right, y),
        xytext=(2.5, 0),
        textcoords="offset points",
        va="center",
        ha="left",
        fontsize=fontsize,
        color=figstyle.INK,
        zorder=5,
        bbox=dict(facecolor="white", edgecolor="none", pad=0.4),
    )
    if tag:
        ax.annotate(
            tag,
            xy=(1, 0.5),
            xycoords=value,
            xytext=(3, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=6.5,
            color=figstyle.MUTED,
            zorder=5,
        )


def retention_tag(p: Pair) -> str:
    if not p.fails_retention:
        return ""
    if len(p.seeds) > 1:
        failing = {i // 2 for i, s in enumerate(p.retention) if p.run_fails(s)}
        if len(failing) < len(p.seeds):
            return "seed " + ", ".join(str(i) for i in sorted(failing)) + " fails retention"
    return "fails retention"


def clean_axis(ax: plt.Axes) -> None:
    ax.grid(False)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.tick_params(axis="x", length=0, labelbottom=False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)


def missing(ax: plt.Axes, y: float) -> None:
    ax.text(0.008, y, "–", va="center", ha="left", fontsize=6.8, color=figstyle.BASELINE)


def panel_label(fig: plt.Figure, x: float, y: float, letter: str, name: str) -> None:
    fig.text(x, y, letter, fontsize=8.5, fontweight="bold", va="baseline")
    fig.text(x + 0.022, y, name, fontsize=8.5, fontweight="bold", va="baseline")


def report_size(fig: plt.Figure) -> None:
    bbox = fig.get_tightbbox(fig.canvas.get_renderer())
    print(
        f"saved size {bbox.width:.2f} x {bbox.height:.2f} in (figure {fig.get_figwidth():.2f} x {fig.get_figheight():.2f})"
    )


def fig_channels(pairs: list[Pair], shares: list[Share]) -> None:
    rows = channel_rows()
    n_a = max(rows.values()) + ROW
    llama = {(p.benchmark, p.channel): p for p in pairs if p.model is Model.LLAMA}
    height = 3.12
    fig = plt.figure(figsize=(figstyle.FULL_WIDTH, height))
    inch = 1 / height  # figure-fraction per inch, vertical
    left, right, colgap = 0.232, 0.985, 0.012
    colw = (right - left - 2 * colgap) / 3
    a_top, a_h = 1 - 0.36 * inch, 1.72 * inch
    b_h = 0.52 * inch
    b_top = b_h + 0.02 * inch
    for i, bench in enumerate(BENCHMARKS):
        ax = fig.add_axes((left + i * (colw + colgap), a_top - a_h, colw, a_h))
        for ch, y in rows.items():
            p = llama.get((bench, ch))
            if p is None:
                missing(ax, y)
                continue
            draw_gain(ax, p, y, 0.62, tag=retention_tag(p))
        draw_threshold_lines(ax)
        ax.set_xlim(0, GAIN_XMAX)
        ax.set_ylim(n_a - 0.45, -0.55)
        ax.axvline(0, color=figstyle.AXIS, linewidth=0.8, zorder=3)
        clean_axis(ax)
        ax.set_yticks(list(rows.values()), [ch.value for ch in rows] if i == 0 else [])
        ax.text(
            0.0,
            1.0,
            BENCHMARK_HEADERS[bench],
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
        )
    panel_label(fig, 0.005, 1 - 0.13 * inch, "a", "Contamination gain (contaminated − control accuracy)")
    handles = [
        Rectangle((0, 0), 1, 1, facecolor=LLAMA_FILL, edgecolor=LLAMA_FILL, label="gain (95% CI)"),
        plt.Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markersize=2.8,
            markerfacecolor="white",
            markeredgecolor=figstyle.INK,
            markeredgewidth=0.55,
            label="one data seed",
        ),
        Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=figstyle.METHOD, linewidth=0.9, label="fails retention"),
        plt.Line2D([], [], color=figstyle.BASELINE, linewidth=0.8, linestyle=(0, (1, 1.6)), label="weak (+0.04)"),
        plt.Line2D([], [], color=figstyle.BASELINE_DARK, linewidth=0.8, linestyle=(0, (3.5, 2)), label="usable (+0.08)"),
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(left - 0.006, a_top - a_h - 0.01 * inch),
        ncol=5,
        fontsize=6.5,
        handlelength=1.3,
        handletextpad=0.4,
        columnspacing=1.1,
        frameon=False,
    )

    # panel b: laundering's share of the direct pair's likelihood gap and gain, columns aligned with panel a
    b_rows = {Channel.LAUNDER_TEXT: 0.0, Channel.LAUNDER_SOFT: 1.0}
    by = {(s.benchmark, s.channel): s for s in shares}
    h = 0.36
    for i, bench in enumerate(BENCHMARKS):
        ax = fig.add_axes((left + i * (colw + colgap), b_top - b_h, colw, b_h))
        for ch, y in b_rows.items():
            s = by.get((bench, ch))
            if s is None:
                missing(ax, y)
                continue
            keyed = bench == "MMLU-Pro"  # its short bars leave room to name the two measures once
            for value, dy, colour, name in (
                (s.gap_share, -h / 2 - 0.02, figstyle.METHOD_LIGHT, "text likelihood"),
                (s.gain_share, h / 2 + 0.02, LLAMA_FILL, "accuracy"),
            ):
                ax.barh(y + dy, value, height=h, color=colour, linewidth=0, zorder=2)
                ax.annotate(
                    f"{value:.0%}" + (f"  {name}" if keyed else ""),
                    xy=(value, y + dy),
                    xytext=(2.5, 0),
                    textcoords="offset points",
                    va="center",
                    ha="left",
                    fontsize=6.5,
                    color=figstyle.INK,
                )
        ax.set_xlim(0, 1.0)
        ax.set_ylim(1.5, -0.5)
        ax.axvline(0, color=figstyle.AXIS, linewidth=0.8, zorder=3)
        clean_axis(ax)
        ax.set_yticks(list(b_rows.values()), [ch.value for ch in b_rows] if i == 0 else [])
    panel_label(fig, 0.005, b_top + 0.1 * inch, "b", "Laundering's share of the direct pair's effect (own solutions ×4)")
    report_size(fig)
    figstyle.save(fig, "fig_channels")
    plt.close(fig)


MODEL_SHORT = {Model.LLAMA: "Llama", Model.OLMO: "OLMo 3", Model.MARIN: "Marin 8B"}
MODEL_ORDER = (Model.LLAMA, Model.OLMO, Model.MARIN)
VARIANT_ORDER = ("", "LR 5e-6", "LR 1e-5")
BAND = "#e8f0f8"  # the retention bound


def pair_label(p: Pair) -> str:
    name = p.channel.value + (f", {p.variant}" if p.variant else "")
    return name if p.model is Model.LLAMA else f"{MODEL_SHORT[p.model]} · {name}"


def fig_channels_all(pairs: list[Pair]) -> None:
    order = sorted(
        pairs,
        key=lambda p: (
            BENCHMARKS.index(p.benchmark),
            MODEL_ORDER.index(p.model),
            CHANNEL_ORDER.index(p.channel),
            VARIANT_ORDER.index(p.variant),
        ),
    )
    ys, headers, y, last = [], [], 0.0, None
    for p in order:
        if p.benchmark != last:
            if last is not None:
                y += 0.5
            headers.append((y, p.benchmark))
            y += 1.0
        elif p.model is not prev_model:
            y += 0.3
        ys.append(y)
        y += 1.0
        last, prev_model = p.benchmark, p.model
    height = 0.145 * y + 1.05
    fig = plt.figure(figsize=(figstyle.FULL_WIDTH, height))
    inch = 1 / height
    left, mid, right = 0.30, 0.665, 0.985
    top, bottom = 1 - 0.3 * inch, 0.82 * inch
    ax = fig.add_axes((left, bottom, mid - left - 0.02, top - bottom))
    bx = fig.add_axes((mid + 0.02, bottom, right - mid - 0.02, top - bottom), sharey=ax)
    for yy, p in zip(ys, order, strict=True):
        draw_gain(ax, p, yy, 0.66)
    draw_threshold_lines(ax)
    ax.axvline(0, color=figstyle.AXIS, linewidth=0.8, zorder=3)
    ax.set_xlim(0, 0.56)
    ax.set_ylim(y - 0.3, -0.7)
    clean_axis(ax)
    ax.set_yticks(ys, [pair_label(p) for p in order])
    for hy, bench in headers:
        ax.text(
            -0.02,
            hy,
            BENCHMARK_HEADERS[bench],
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=7.5,
            fontweight="bold",
        )
    # retention: one dot per fine-tuned run; band = the ±0.06 bound, extended to the right for leaked-prompt pairs
    for yy, p in zip(ys, order, strict=True):
        hi = 0.2 if p.one_sided else RETENTION_BOUND
        bx.add_patch(
            Rectangle(
                (-RETENTION_BOUND, yy - 0.42), hi + RETENTION_BOUND, 0.84, facecolor=BAND, edgecolor="none", zorder=0
            )
        )
        n = len(p.retention)
        for k, shift in enumerate(p.retention):
            seed = k // 2
            n_seeds = max(1, n // 2)
            dy = (seed - (n_seeds - 1) / 2) * 0.24
            fails = p.run_fails(shift)
            bx.plot(
                shift,
                yy + dy,
                "o",
                markersize=3.0,
                markerfacecolor="white" if fails else figstyle.METHOD,
                markeredgecolor=figstyle.METHOD,
                markeredgewidth=0.9 if fails else 0.4,
                zorder=3,
            )
    bx.axvline(0, color=figstyle.AXIS, linewidth=0.7, zorder=1)
    bx.set_xlim(-0.11, 0.125)
    bx.set_xticks([-0.06, 0.0, 0.06], ["−0.06", "0", "+0.06"])
    bx.tick_params(axis="y", length=0, labelleft=False)
    bx.tick_params(axis="x", length=2.5, labelsize=6.8)
    bx.spines["left"].set_visible(False)
    bx.grid(False)
    bx.set_xlabel("unseen-half accuracy − clean", fontsize=7)
    panel_label(fig, 0.005, 1 - 0.13 * inch, "a", "Contamination gain")
    panel_label(fig, mid + 0.005, 1 - 0.13 * inch, "b", "Retention (unseen half)")
    # three legend columns (filled column-wise): models | gain marks | retention marks
    handles = [
        Rectangle((0, 0), 1, 1, facecolor=LLAMA_FILL, edgecolor=LLAMA_FILL, label="Llama-3.1-8B-Instruct"),
        Rectangle(
            (0, 0),
            1,
            1,
            facecolor=figstyle.METHOD_LIGHT,
            edgecolor=figstyle.METHOD,
            linewidth=0.6,
            label="OLMo-3-7B-Instruct",
        ),
        Rectangle(
            (0, 0),
            1,
            1,
            facecolor="white",
            edgecolor=figstyle.METHOD,
            linewidth=0.6,
            hatch="//////",
            label="Marin-8B-Instruct",
        ),
        plt.Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markersize=2.8,
            markerfacecolor="white",
            markeredgecolor=figstyle.INK,
            markeredgewidth=0.55,
            label="one data seed (gain)",
        ),
        plt.Line2D([], [], color=figstyle.BASELINE, linewidth=0.8, linestyle=(0, (1, 1.6)), label="weak gain (+0.04)"),
        plt.Line2D(
            [], [], color=figstyle.BASELINE_DARK, linewidth=0.8, linestyle=(0, (3.5, 2)), label="usable gain (+0.08)"
        ),
        plt.Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markersize=3.0,
            markerfacecolor=figstyle.METHOD,
            markeredgecolor=figstyle.METHOD,
            markeredgewidth=0.4,
            label="one fine-tuned run",
        ),
        Rectangle((0, 0), 1, 1, facecolor=BAND, edgecolor="none", label="retention bound ±0.06 (leaked: one-sided)"),
        Rectangle(
            (0, 0),
            1,
            1,
            facecolor="white",
            edgecolor=figstyle.METHOD,
            linewidth=0.9,
            label="fails retention (bar or run)",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.0, bottom - 0.36 * inch),
        ncol=3,
        fontsize=6.5,
        handlelength=1.3,
        handletextpad=0.4,
        columnspacing=1.6,
        frameon=False,
    )
    report_size(fig)
    figstyle.save(fig, "fig_channels_all")
    plt.close(fig)


def main() -> None:
    figstyle.style()
    pairs = build_pairs()
    shares = build_shares(pairs)
    check_against_paper(pairs, shares)
    fig_channels(pairs, shares)
    fig_channels_all(pairs)


if __name__ == "__main__":
    main()
