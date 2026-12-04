# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tables and figures of the method loop from the scored runs of :mod:`method_scorer`.

- ``plane``: the fidelity–resistance plane of the family sweep (gain removed against strict and equatable fidelity,
  95% item-bootstrap intervals), PNG and PDF in the paper style (``p1_plot.style``).
- ``ledger``: one markdown row per run for ``notes/method_ledger.md``.
- ``noise``: the spread of repeated runs (identity ×3, one strategy ×3).

\b
  uv run --no-sync python -m experiments.contamination_resistance.method_report plane --items dev60 \\
      --tags identity@2 plus13 paraphrase ... --out reports/2026-11-30/method/sweep_plane_dev60
"""

import argparse
import hashlib
import json
import math

import matplotlib
import matplotlib.transforms

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.contamination_resistance.method_scorer import (
    EQUATABLE_MAX_DACC,
    IDENTITY,
    MAX_WORDS,
    METHOD_DIR,
    MODELS,
    NUM_RESAMPLES,
    NUM_SAMPLES,
    SEED,
    STRICT_MAX_DACC,
    Decoded,
    ItemSet,
    RunPaths,
    item_ids,
    metrics,
    normalizers,
    p1_eval_rows,
    point_scores,
    score,
    score_arrays,
    selection_gain,
)
from experiments.contamination_resistance.p1_plot import style
from experiments.contamination_resistance.p1_reward import NUM_GROUPS, TAU, item_groups

BLUE, TEAL, GREEN, GRAY = "#1f77b4", "#12a4a4", "#2ca02c", "#8a8f98"
ANSWER_KEEPING = ("paraphrase", "new_story", "nonce_entities", "format_shift", "reorder")
ANSWER_CHANGING = (
    "new_numbers",
    "different_target",
    "inverse",
    "counterfactual",
    "answer_keying",
    "relation_swap",
    "bundle",
    "story_numbers_reorder",
)
SEEDED = ("grader_seeded", "self_seeded")
CLASSES = (
    ("answer kept", ANSWER_KEEPING, BLUE, "o"),
    ("answer changed", ANSWER_CHANGING, TEAL, "s"),
    ("seeded per sample", SEEDED, GREEN, "D"),
    ("reference / handcrafted baseline", ("identity", "plus13", "itd", "mimic", "varbench_matched"), GRAY, "^"),
)


def family_of(tag: str) -> str:
    return tag.split("@")[0]


def load_score(item_set: ItemSet, tag: str) -> dict:
    return json.loads((RunPaths.of(item_set, tag).root / "score.json").read_text())


def ledger_row(r: dict, idea: str, prompt_file: str, decision: str) -> str:
    e = {
        k: r[k]["estimate"]
        for k in ("coverage", "fid", "fid_eq", "removed", "removed_v3", "dacc", "score_strict", "score_eq")
    }
    return (
        f"| {r['tag']} | {family_of(r['tag'])} | {idea} | {prompt_file} | {r.get('words', 0)} | {e['coverage']:.2f} | "
        f"{e['fid']:.2f} | {e['fid_eq']:.2f} | {e['removed']:.2f} | {e['removed_v3']:.2f} | {e['dacc']:+.3f} | "
        f"{e['score_strict']:.2f} / {e['score_eq']:.2f} | {decision} |"
    )


def noise(
    results: list[dict],
    keys: tuple[str, ...] = ("removed", "removed_v3", "fid", "fid_eq", "dacc", "score_strict", "score_eq", "coverage"),
) -> dict:
    """Mean and SD (ddof 1) of each metric over repeated runs of one variant."""
    return {
        k: {
            "mean": float(np.mean([r[k]["estimate"] for r in results])),
            "sd": float(np.std([r[k]["estimate"] for r in results], ddof=1)),
        }
        for k in keys
    }


LABEL_MIN_REMOVED = 0.25  # direct labels for the leading strategies and the references; the table lists all


LABEL_OFFSETS = (
    (5, 4, "left"),
    (5, -10, "left"),
    (-5, 4, "right"),
    (-5, -10, "right"),
    (5, 13, "left"),
    (5, -19, "left"),
)


def place_labels(fig, labels: list, markers: list) -> None:
    """Direct labels, each at the first offset whose box overlaps no marker and no label already placed (greedy)."""
    fig.canvas.draw()
    placed = []
    for ax, x, y in markers:
        px, py = ax.transData.transform((x, y))
        placed.append(matplotlib.transforms.Bbox([[px - 9, py - 9], [px + 9, py + 9]]))
    for ax, text, x, y in sorted(labels, key=lambda t: -t[3]):
        for dx, dy, ha in LABEL_OFFSETS:
            t = ax.annotate(
                text, (x, y), textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=6.8, color="#1f2328", zorder=4
            )
            box = t.get_window_extent(fig.canvas.get_renderer()).expanded(1.05, 1.15)
            if not any(box.overlaps(b) for b in placed):
                placed.append(box)
                break
            t.remove()
        else:
            placed.append(
                ax.annotate(
                    text, (x, y), textcoords="offset points", xytext=(5, 4), fontsize=6.8, color="#1f2328", zorder=4
                ).get_window_extent(fig.canvas.get_renderer())
            )


def plot_plane(results: list[dict], title: str, path_stem: str, label_all: bool = False) -> None:
    style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True, layout="constrained")
    labels: list = []
    markers: list = []
    used_classes: set[str] = set()
    for ax, key, label in (
        (axes[0], "fid", "strict fidelity F (per-item accuracy kept,\nrelative to re-decoding the original)"),
        (axes[1], "fid_eq", "equatable fidelity F (item-difficulty correlation,\nrelative to re-decoding the original)"),
    ):
        for r in results:
            fam = family_of(r["tag"])
            cls = next((c for c in CLASSES if fam in c[1]), CLASSES[-1])
            x, y = r[key], r["removed"]
            if math.isnan(x["estimate"]) or math.isnan(y["estimate"]):
                continue
            ax.errorbar(
                x["estimate"],
                y["estimate"],
                xerr=[[x["estimate"] - x["low"]], [x["high"] - x["estimate"]]],
                yerr=[[y["estimate"] - y["low"]], [y["high"] - y["estimate"]]],
                fmt=cls[3],
                color=cls[2],
                markersize=6,
                markeredgecolor="white",
                markeredgewidth=0.9,
                elinewidth=0.7,
                ecolor=(*matplotlib.colors.to_rgb(cls[2]), 0.35),
                capsize=0,
                zorder=3,
            )
            markers.append((ax, x["estimate"], y["estimate"]))
            used_classes.add(cls[0])
            if label_all or y["estimate"] >= LABEL_MIN_REMOVED or fam in CLASSES[-1][1]:
                labels.append((ax, fam.replace("_", " "), x["estimate"], y["estimate"]))
        ax.axhline(0, color=(0.12, 0.14, 0.16, 0.45), linewidth=0.8, zorder=1)
        ax.set_xlabel(label)
    axes[0].set_ylabel("contamination gain removed\non affected items")
    handles = [
        plt.Line2D([], [], marker=m, color=c, linestyle="", markersize=6, markeredgecolor="white", label=n)
        for n, _, c, m in CLASSES
        if n in used_classes
    ]
    axes[1].legend(handles=handles, loc="lower left", fontsize=7, frameon=False)
    axes[0].set_title(title)
    place_labels(fig, labels, markers)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def spearman(x: list[float], y: list[float]) -> float:
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def rescoring_tables(item_sets: list[ItemSet], tags: list[str]) -> str:
    """Appendix A1/A3/A4 from existing runs: reward v2 vs v3, samples per item, iteration-set size."""
    lines = []
    for items in item_sets:
        by_n = {n: [score(items, t, n=n) for t in tags] for n in (4, 8, 16)}
        full = by_n[16]
        lines.append(f"### {items.value}: {len(tags)} strategies")
        lines.append(
            "| comparison | Spearman (removed) | Spearman (score equatable) | top-3 equal | mean 95% CI width of removed |"
        )
        lines.append("|---|---|---|---|---|")
        for n in (4, 8, 16):
            r = by_n[n]
            top = lambda rs, k: {
                t for t, _ in sorted(zip(tags, [x[k]["estimate"] for x in rs]), key=lambda z: -z[1])[:3]
            }
            width = np.mean([x["removed"]["high"] - x["removed"]["low"] for x in r])
            lines.append(
                f"| {n} samples vs 16 | {spearman([x['removed']['estimate'] for x in r], [x['removed']['estimate'] for x in full]):.2f} | "
                f"{spearman([x['score_eq']['estimate'] for x in r], [x['score_eq']['estimate'] for x in full]):.2f} | "
                f"{top(r, 'removed') == top(full, 'removed')} | {width:.3f} |"
            )
        v2 = [x["removed"]["estimate"] for x in full]
        v3 = [x["removed_v3"]["estimate"] for x in full]
        s3 = [x["score_v3_eq"]["estimate"] for x in full]
        lines.append(
            f"| reward v3 vs v2 (16 samples) | {spearman(v3, v2):.2f} | {spearman(s3, [x['score_eq']['estimate'] for x in full]):.2f} | "
            f"{ {t for t, _ in sorted(zip(tags, v3), key=lambda z: -z[1])[:3]} == {t for t, _ in sorted(zip(tags, v2), key=lambda z: -z[1])[:3]} } | — |"
        )
        lines.append("")
    return "\n".join(lines)


def plot_replay(replay: list[dict], removed: dict[str, dict], path_stem: str) -> None:
    """Q7: per family, how much of the memorized solution the contaminated model replays, and how much gain is removed."""
    style()
    order = [r["family"] for r in sorted(replay, key=lambda r: -r["K_overlap"])]
    by = {r["family"]: r for r in replay}
    y = np.arange(len(order))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True, layout="constrained")
    axes[0].barh(y + 0.18, [by[f]["K_overlap"] for f in order], height=0.34, color=BLUE, label="contaminated model")
    axes[0].barh(y - 0.18, [by[f]["R_overlap"] for f in order], height=0.34, color=GRAY, label="control")
    axes[0].set_xlabel("share of the memorized solution's 8-grams\nin the reply (numbers dropped)")
    axes[0].legend(loc="lower right", fontsize=7, frameon=False)
    axes[0].set_yticks(y, [f.replace("_", " ") for f in order])
    axes[0].invert_yaxis()
    axes[0].set_title("a. Replay of the memorized solution")
    est = [removed[f]["removed"]["estimate"] for f in order]
    err = [
        [removed[f]["removed"]["estimate"] - removed[f]["removed"]["low"] for f in order],
        [removed[f]["removed"]["high"] - removed[f]["removed"]["estimate"] for f in order],
    ]
    axes[1].barh(
        y, est, height=0.5, color=TEAL, xerr=err, error_kw={"elinewidth": 0.7, "ecolor": (0.12, 0.14, 0.16, 0.5)}
    )
    axes[1].axvline(0, color=(0.12, 0.14, 0.16, 0.45), linewidth=0.8)
    axes[1].set_xlabel("contamination gain removed\non affected items (95% CI)")
    axes[1].set_title("b. Gain removed")
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def gepa_curve(run: str) -> dict:
    """From a GEPA run's evals log: per candidate, its mean val score once all val groups were scored, and the
    number of group evaluations spent by then (GEPA's metric calls), plus the best-so-far curve."""
    root = METHOD_DIR / "gepa" / run
    config = json.loads((root / "config.json").read_text())
    rows = [json.loads(line) for line in open(root / "evals.jsonl")]
    val_groups = config["val_groups"]
    seen: dict[str, dict[str, float]] = {}
    points, best, curve = [], -math.inf, []
    for calls, r in enumerate(rows, start=1):
        if not r["group"].startswith("dev2/"):
            continue
        scores = seen.setdefault(r["tag"], {})
        if r["group"] in scores:  # a resumed run re-logs cached evaluations
            continue
        scores[r["group"]] = r["score"]
        if len(scores) == val_groups:
            mean = float(np.mean(list(scores.values())))
            points.append({"tag": r["tag"], "calls": calls, "val": mean})
            best = max(best, mean)
            curve.append((calls, best))
    return {"run": run, "config": config, "points": points, "curve": curve, "total_calls": len(rows)}


def plot_gepa(runs: list[str], path_stem: str, title: str) -> None:
    style()
    fig, ax = plt.subplots(figsize=(4.8, 3.4), layout="constrained")
    colors = [BLUE, TEAL, GREEN, "#13315c", GRAY, "#22748b", "#5b8c5a"]
    for k, run in enumerate(runs):
        c = gepa_curve(run)
        if not c["curve"]:
            continue
        xs = [x for x, _ in c["curve"]] + [c["total_calls"]]
        ys = [y for _, y in c["curve"]] + [c["curve"][-1][1]]
        ax.step(xs, ys, where="post", color=colors[k % len(colors)], linewidth=2, label=run)
        ax.scatter(
            [p["calls"] for p in c["points"]],
            [p["val"] for p in c["points"]],
            s=22,
            color=colors[k % len(colors)],
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
    ax.set_xlabel("group evaluations (GEPA metric calls)")
    ax.set_ylabel("validation score (mean over dev2 groups)")
    ax.set_title(title)
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


SELECTION_MODES = {"strict": ("strict", "strict_ramp"), "equatable": ("equatable",)}
SELECTION_GUARD = {"strict": STRICT_MAX_DACC, "equatable": EQUATABLE_MAX_DACC}


def dev2_groups() -> list[list[str]]:
    """The 11 dev2 groups of :func:`method_gepa.make_groups` (same stratification, same order)."""
    ids = item_ids(ItemSet.DEV2)
    selection = p1_eval_rows()
    affected = np.array([selection_gain(selection, x) >= TAU for x in ids])
    return [sorted(ids[i] for i in g) for g in item_groups(ids, affected, NUM_GROUPS)]


def mode_score(m: dict, mode: str) -> float:
    """A group's selection score: removed × F of the mode (equatable: 0 past the 0.10 shift)."""
    if mode == "strict":
        return float(m["removed"] * m["fid"])
    return float(m["removed"] * m["fid_eq"]) if abs(m["dacc"]) <= EQUATABLE_MAX_DACC else 0.0


def gepa_candidates(mode: str) -> dict[str, dict]:
    """Every candidate (seed or proposal) of the GEPA runs of a selection mode: tag -> runs, text, seed family."""
    out: dict[str, dict] = {}
    for root in sorted((METHOD_DIR / "gepa").iterdir()):
        config = json.loads((root / "config.json").read_text())
        if config["mode"] not in SELECTION_MODES[mode]:
            continue
        prompt_dir = METHOD_DIR.parent.parent.parent / "prompts" / "gepa" / root.name
        for f in sorted(prompt_dir.glob("gepa-*.txt")):
            c = out.setdefault(
                f.stem, {"tag": f.stem, "runs": [], "text": f.read_text().strip(), "family": config["seed_family"]}
            )
            c["runs"].append(root.name)
    return out


def complete_on_dev2(tag: str) -> bool:
    """Every dev2 item rewritten, and every valid rewrite decoded by all three models."""
    paths = RunPaths.of(ItemSet.DEV2, tag)
    if not paths.rewrites.exists():
        return False
    rows = [json.loads(line) for line in open(paths.rewrites)]
    if len({r["id"] for r in rows}) < len(item_ids(ItemSet.DEV2)):
        return False
    valid = {r["id"] for r in rows if r["status"] == "ok"}
    for model in MODELS:
        path = paths.decodes(model)
        if not path.exists() or not valid <= {json.loads(line)["id"] for line in open(path)}:
            return False
    return True


def paired_score_difference(tag: str, base: str, mode: str) -> dict:
    """Whole-dev2 removed × F (no guard) of ``tag`` minus ``base``, with a 95% interval from shared item resamples."""
    ids = item_ids(ItemSet.DEV2)
    reference, identity = Decoded.reference(ItemSet.DEV2), Decoded.load(ItemSet.DEV2, IDENTITY, texts=False)
    phi_i, corr_i = normalizers(ids, reference, identity, NUM_SAMPLES)
    arrays = [
        score_arrays(ids, Decoded.load(ItemSet.DEV2, t, texts=False), reference, identity, NUM_SAMPLES)
        for t in (tag, base)
    ]
    fid = "fid" if mode == "strict" else "fid_eq"

    def diff(idx: np.ndarray) -> float:
        a, b = (metrics(s, idx, phi_i, corr_i) for s in arrays)
        return a["removed"] * a[fid] - b["removed"] * b[fid]

    rng = np.random.default_rng(SEED)
    draws = np.array([diff(rng.integers(0, len(ids), size=len(ids))) for _ in range(NUM_RESAMPLES)])
    draws = draws[~np.isnan(draws)]
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"estimate": diff(np.arange(len(ids))), "low": float(low), "high": float(high)}


def selection_table(mode: str, extra_tags: list[str]) -> dict:
    """Card M4/M5's selection on dev2 for one mode: every complete candidate's group-mean score, whole-dev2 numbers
    with intervals and guard, and its paired difference from its seed."""
    groups, all_ids = dev2_groups(), item_ids(ItemSet.DEV2)
    candidates = gepa_candidates(mode)
    for tag in extra_tags:
        candidates.setdefault(tag, {"tag": tag, "runs": [], "text": "", "family": tag})
    rows = []
    for tag, c in candidates.items():
        if not complete_on_dev2(tag):
            continue
        group_scores = [mode_score(point_scores(ItemSet.DEV2, tag, g, all_ids), mode) for g in groups]
        whole = score(ItemSet.DEV2, tag)
        rows.append(
            c
            | {
                "group_mean": float(np.mean(group_scores)),
                "group_sd": float(np.std(group_scores, ddof=1)),
                "group_se": float(np.std(group_scores, ddof=1) / math.sqrt(len(groups))),
                "guard": abs(whole["dacc"]["estimate"]) <= SELECTION_GUARD[mode],
                "whole": whole,
                "words": len(c["text"].split()) if c["text"] else 0,
            }
        )
    rows.sort(key=lambda r: -r["group_mean"])
    return {"mode": mode, "rows": rows}


def selection_markdown(result: dict) -> str:
    fid = "fid" if result["mode"] == "strict" else "fid_eq"
    lines = [
        f"| candidate | seed family | runs | words | group mean ± SE | removed | F {result['mode']} | Δacc | guard | coverage |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in result["rows"]:
        w = r["whole"]
        lines.append(
            f"| {r['tag']} | {r['family']} | {', '.join(r['runs'])} | {r['words']} | {r['group_mean']:.3f} ± {r['group_se']:.3f} | "
            f"{w['removed']['estimate']:.2f} [{w['removed']['low']:.2f}, {w['removed']['high']:.2f}] | "
            f"{w[fid]['estimate']:.2f} | {w['dacc']['estimate']:+.3f} [{w['dacc']['low']:+.3f}, {w['dacc']['high']:+.3f}] | "
            f"{'pass' if r['guard'] else 'fail'} | {w['coverage']['estimate']:.2f} |"
        )
    return "\n".join(lines)


GEPA_LEDGER_KEYS = ("coverage", "fid", "fid_eq", "removed", "removed_v3", "dacc")


def gepa_ledger_rows(run: str) -> list[str]:
    """One ledger row per candidate of a GEPA run: metrics averaged over the val groups it was scored on, or over the
    minibatch it was rejected on, with the reflector's word count and the run's decision."""
    root = METHOD_DIR / "gepa" / run
    config = json.loads((root / "config.json").read_text())
    evals: dict[str, dict[str, dict]] = {}
    for line in open(root / "evals.jsonl"):
        r = json.loads(line)
        evals.setdefault(r["tag"], {})[r["group"]] = r
    parents, over_limit = {}, []
    for line in open(root / "proposals.jsonl") if (root / "proposals.jsonl").exists() else []:
        r = json.loads(line)
        if r["accepted"]:
            parents["gepa-" + hashlib.sha256(r["text"].encode()).hexdigest()[:12]] = r["parent"]
        else:
            over_limit.append(over_limit_row(run, config, r))
    prompt_dir = METHOD_DIR.parent.parent.parent / "prompts" / "gepa" / run
    rows = []
    for tag, groups in evals.items():
        val = {g: r for g, r in groups.items() if g.startswith("dev2/")}
        used = val or groups
        m = {k: float(np.mean([r["metrics"][k] for r in used.values()])) for k in GEPA_LEDGER_KEYS}
        mean_score = float(np.mean([r["score"] for r in used.values()]))
        words = len((prompt_dir / f"{tag}.txt").read_text().split())
        if tag not in parents:
            idea, decision = (
                f"GEPA {run}: seed ({config['seed_family']})",
                f"seed; val {mean_score:.3f} ({len(val)} groups)",
            )
        elif val:
            idea, decision = (
                f"GEPA {run}: proposal from {parents[tag]}",
                f"accepted on minibatch; val {mean_score:.3f} ({len(val)} groups)",
            )
        else:
            idea, decision = (
                f"GEPA {run}: proposal from {parents[tag]}",
                f"rejected on minibatch ({mean_score:.3f} on {len(groups)} train groups)",
            )
        rows.append(
            f"| {tag} | {config['seed_family']} | {idea} | prompts/gepa/{run}/{tag}.txt | {words} | {m['coverage']:.2f} | "
            f"{m['fid']:.2f} | {m['fid_eq']:.2f} | {m['removed']:.2f} | {m['removed_v3']:.2f} | {m['dacc']:+.3f} | "
            f"{mean_score:.2f} ({config['mode']}, group mean) | {decision} |"
        )
    return rows + over_limit


def over_limit_row(run: str, config: dict, proposal: dict) -> str:
    """Ledger row of a reflection reply over the word limit: never scored; its text is in proposals.jsonl."""
    tag = "gepa-" + hashlib.sha256(proposal["text"].encode()).hexdigest()[:12]
    return (
        f"| {tag} | {config['seed_family']} | GEPA {run}: proposal from {proposal['parent']} (over the limit) | "
        f"gepa/{run}/proposals.jsonl | {proposal['words']} | — | — | — | — | — | — | — | "
        f"rejected: {proposal['words']} words > {MAX_WORDS}, not scored |"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cmd", choices=("plane", "ledger", "noise", "rescoring", "replay", "gepa", "select", "paired", "gepa-ledger")
    )
    parser.add_argument("--items", type=ItemSet, required=True)
    parser.add_argument("--tags", nargs="+", required=True)
    parser.add_argument("--title", default="")
    parser.add_argument("--out", default=None)
    parser.add_argument("--label-all", action="store_true")
    parser.add_argument("--mode", choices=tuple(SELECTION_MODES), default="strict")
    args = parser.parse_args()
    if args.cmd == "select":
        result = selection_table(args.mode, [t for t in args.tags if t != "-"])
        (METHOD_DIR / f"selection_dev2_{args.mode}.json").write_text(json.dumps(result, indent=2))
        print(selection_markdown(result))
        return
    if args.cmd == "gepa-ledger":
        for run in args.tags:
            print("\n".join(gepa_ledger_rows(run)))
        return
    if args.cmd == "paired":
        tag, base = args.tags
        print(json.dumps(paired_score_difference(tag, base, args.mode)))
        return
    if args.cmd == "gepa":
        for run in args.tags:
            c = gepa_curve(run)
            print(run, c["total_calls"], [(p["tag"][-6:], p["calls"], round(p["val"], 3)) for p in c["points"]])
        plot_gepa(args.tags, args.out, args.title)
        return
    if args.cmd == "replay":
        replay = json.loads((METHOD_DIR / f"replay_{args.items.value}.json").read_text())
        plot_replay(replay, {r["family"]: load_score(args.items, r["family"]) for r in replay}, args.out)
        return
    if args.cmd == "rescoring":
        print(rescoring_tables([args.items], args.tags))
        return
    results = [load_score(args.items, t) for t in args.tags]
    if args.cmd == "plane":
        plot_plane(results, args.title, args.out, args.label_all)
    elif args.cmd == "ledger":
        for r in results:
            print(ledger_row(r, "", f"prompts/families/{family_of(r['tag'])}.txt", ""))
    else:
        print(json.dumps(noise(results), indent=2))


if __name__ == "__main__":
    main()
