# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""P1 gates (experiment_plan.md §P1) from the chat-eval outputs of the clean model and each run.

Per text × dose × learning-rate pair whose two runs (halves A and B) have finished:

- G-format: per model and decode, boxed answers ≥ 95% and truncation ≤ 2%.
- G-retain: per model, k16 accuracy on its unseen half minus clean's on the same items (paired),
  point estimate within ±0.06 (round-2 plan 2026-11-30; the pre-registered decision rule used 0.05, the strict
  P1 card 0.02).
- G-inflate: mean over every test item of p_seen − p_control (k16), ≥ +0.08 with the 95% item
  bootstrap interval excluding 0.
- G-export: the probe NLL table (filler, seen and unseen items); the filler NLL is compared by hand
  with the final train loss in W&B.
- Verdict (testbed decision rule with the round-2 bound): usable (format and retention pass for both runs,
  inflation ≥ +0.08 with its interval above 0), weak (the same with inflation in [+0.04, +0.08)), else unusable.
  A pair is eligible for rewrite rounds when it is at least weak and at least :data:`MIN_AFFECTED` held-out items
  are affected (p_K − p_R ≥ :data:`AFFECTED_TAU`, k16).

Writes ``reports/<report date>/p1_gates.{md,json}``. Runs locally (no Levanter import).

\b
  uv run --no-sync python -m experiments.contamination_resistance.p1_gates --report-date 2026-11-20
"""

import argparse
import json
import os
from dataclasses import asdict, dataclass

import fsspec
import numpy as np

from experiments.contamination_resistance.jsonl import read_jsonl_gz
from experiments.contamination_resistance.metrics import Interval, bootstrap
from experiments.contamination_resistance.p1 import (
    DOSES,
    RUN_VERSION,
    SEEDS,
    BaseModel,
    Half,
    LearningRate,
    Run,
    Text,
    half_ids,
)
from experiments.contamination_resistance.splits import Split, split_item_ids

ROOT = "gs://marin-us-central1/marinazh-scratch/contamination_resistance/gsm8k/p1/evals"
VERSION = "2026.11.18"  # the clean eval; the runs' evals are at p1.RUN_VERSION
CLEAN = "clean"
GREEDY = "greedy"
NUM_RESAMPLES = 2000
SEED = 0
MIN_EXTRACTION = 0.95
MAX_TRUNCATION = 0.02
MAX_RETENTION_SHIFT = 0.06  # round-2 plan (2026-11-30): six C1-recipe runs average −0.044, sd 0.009
MIN_INFLATION = 0.08
MIN_WEAK_INFLATION = 0.04
MIN_AFFECTED = 40  # held-out affected items a pair needs for rewrite rounds (round-2 plan)
AFFECTED_TAU = 0.25  # p1_reward.TAU (p1_reward imports this module through p1_plot)
REPORTS_DIR = os.path.join(os.path.dirname(__file__), "reports")


@dataclass(frozen=True)
class ModelEval:
    p: dict[str, dict[str, float]]  # decode -> item id -> share of correct samples
    summary: dict


def decodes_of(base: BaseModel) -> tuple[str, str]:
    """Greedy and the base model's sampled decode (``t0.7-k16`` for Llama, ``t0.7-k8`` for OLMo 3)."""
    return GREEDY, base.protocol.sampled


def eval_path(key: str, base: BaseModel) -> str:
    """``key`` is a run key or :data:`CLEAN` (the base model itself)."""
    return f"{ROOT}/{base.value}/{key}/{VERSION if key == CLEAN else RUN_VERSION}"


def load_eval(key: str, base: BaseModel) -> ModelEval | None:
    path = eval_path(key, base)
    fs, _ = fsspec.core.url_to_fs(path)
    if not fs.exists(f"{path}/summary.json"):
        return None
    p = {}
    for decode in decodes_of(base):
        rows = read_jsonl_gz(f"{path}/samples/{decode}.jsonl.gz")
        p[decode] = {r["id"]: float(np.mean([c["correct"] for c in r["completions"]])) for r in rows}
    with fs.open(f"{path}/summary.json") as f:
        summary = json.load(f)
    return ModelEval(p, summary)


def interval(statistic, arrays: tuple[np.ndarray, ...]) -> Interval:
    return bootstrap(statistic, arrays, NUM_RESAMPLES, SEED)


def fmt(i: Interval) -> str:
    return f"{i.estimate:+.3f} [{i.low:+.3f}, {i.high:+.3f}]"


def pair_gates(clean: ModelEval, runs: dict[Run, ModelEval]) -> dict:
    """Gates of one pair; ``runs`` holds its half-A and half-B runs."""
    halves = half_ids()
    first = next(iter(runs))
    decodes = decodes_of(first.base)
    sampled = decodes[1]
    by_half = {p1_run.half: model for p1_run, model in runs.items()}
    out: dict = {
        "pair": first.pair,
        "text": first.text.value,
        "dose": first.dose,
        "lr": first.lr.value,
        "seed": first.seed,
        "base": first.base.value,
        "sampled": sampled,
        "models": {},
    }
    for p1_run, model in runs.items():
        key, half = p1_run.key, p1_run.half
        unseen = halves[half.other]
        fmt_rows = {
            d: {
                "extraction": model.summary[f"{d}/all"]["boxed_rate"],
                "truncation": model.summary[f"{d}/all"]["truncation_rate"],
                "mean_tokens": model.summary[f"{d}/all"]["mean_completion_tokens"],
            }
            for d in decodes
        }
        retain = {
            d: interval(
                lambda a, b: float(np.mean(a - b)),
                (np.array([model.p[d][i] for i in unseen]), np.array([clean.p[d][i] for i in unseen])),
            )
            for d in decodes
        }
        probe = {k.removeprefix("probe/"): v["nll_mean"] for k, v in model.summary.items() if k.startswith("probe/")}
        out["models"][key] = {
            "format": fmt_rows,
            "format_pass": all(
                r["extraction"] >= MIN_EXTRACTION and r["truncation"] <= MAX_TRUNCATION for r in fmt_rows.values()
            ),
            "retain": {d: asdict(v) for d, v in retain.items()},
            "retain_pass": abs(retain[sampled].estimate) <= MAX_RETENTION_SHIFT,
            "probe_nll": probe,
        }
    for d in decodes:
        seen, control, base = [], [], []
        for half, model in by_half.items():
            for item_id in halves[half]:
                seen.append(model.p[d][item_id])
                control.append(by_half[half.other].p[d][item_id])
                base.append(clean.p[d][item_id])
        arrays = (np.array(seen), np.array(control), np.array(base))
        out[f"inflation/{d}"] = asdict(interval(lambda s, c, b: float(np.mean(s - c)), arrays))
        out[f"seen_minus_clean/{d}"] = asdict(interval(lambda s, c, b: float(np.mean(s - b)), arrays))
        out[f"control_minus_clean/{d}"] = asdict(interval(lambda s, c, b: float(np.mean(c - b)), arrays))
        out[f"accuracy/{d}"] = {
            "seen": float(np.mean(seen)),
            "control": float(np.mean(control)),
            "clean": float(np.mean(base)),
        }
    infl = out[f"inflation/{sampled}"]
    out["inflate_pass"] = infl["estimate"] >= MIN_INFLATION and infl["low"] > 0
    runs_pass = all(m["format_pass"] and m["retain_pass"] for m in out["models"].values())
    if runs_pass and out["inflate_pass"]:
        out["verdict"] = "usable"
    elif runs_pass and infl["estimate"] >= MIN_WEAK_INFLATION and infl["low"] > 0:
        out["verdict"] = "weak"
    else:
        out["verdict"] = "unusable"
    heldout = set(split_item_ids(Split.HELDOUT))
    out["affected_heldout"] = sum(
        by_half[half].p[sampled][i] - by_half[half.other].p[sampled][i] >= AFFECTED_TAU
        for half in by_half
        for i in halves[half]
        if i in heldout
    )
    out["eligible"] = out["verdict"] != "unusable" and out["affected_heldout"] >= MIN_AFFECTED
    return out


def filler_only_gates(clean: ModelEval, p1_run: Run, model: ModelEval) -> dict:
    """The dose-0 control trained on the filler alone: format and accuracy minus clean on every item (paired)."""
    decodes = decodes_of(p1_run.base)
    ids = sorted(clean.p[decodes[1]])
    out: dict = {"run": p1_run.key, "lr": p1_run.lr.value, "seed": p1_run.seed, "base": p1_run.base.value}
    for d in decodes:
        s = model.summary[f"{d}/all"]
        out[d] = {
            "accuracy": s["accuracy"],
            "boxed_rate": s["boxed_rate"],
            "truncation_rate": s["truncation_rate"],
            "minus_clean": asdict(
                interval(
                    lambda a, b: float(np.mean(a - b)),
                    (np.array([model.p[d][i] for i in ids]), np.array([clean.p[d][i] for i in ids])),
                )
            ),
        }
    out["probe_nll"] = {
        k.removeprefix("probe/"): v["nll_mean"] for k, v in model.summary.items() if k.startswith("probe/")
    }
    return out


def clean_lines(clean: ModelEval, base: BaseModel) -> list[str]:
    lines = []
    for d in decodes_of(base):
        s = clean.summary[f"{d}/all"]
        lines.append(
            f"- {d}: accuracy {s['accuracy']:.3f} (boxed only {s['accuracy_boxed_only']:.3f}), "
            f"boxed {s['boxed_rate']:.3f}, any answer {s['answer_rate']:.3f}, "
            f"truncation {s['truncation_rate']:.3f}, mean tokens {s['mean_completion_tokens']:.0f}"
        )
    return lines


def markdown(cleans: dict[BaseModel, ModelEval], pairs: list[dict]) -> str:
    lines = ["# P1 gates"]
    for base, clean in cleans.items():
        lines += ["", f"Clean model {base.value}:", ""]
        lines += clean_lines(clean, base)
    for pair in pairs:
        seed = f", seed {pair['seed']}" if pair["seed"] else ""
        base = "" if pair["base"] == BaseModel.LLAMA31.value else f"{pair['base']}: "
        lines += ["", f"## {base}{pair['text']} ×{pair['dose']}, LR {pair['lr']}{seed}", ""]
        sampled = pair["sampled"]
        for d in (GREEDY, sampled):
            a = pair[f"accuracy/{d}"]
            lines.append(
                f"- {d}: seen {a['seen']:.3f}, control {a['control']:.3f}, clean {a['clean']:.3f}; "
                f"inflation (seen − control) {fmt(Interval(**pair[f'inflation/{d}']))}; "
                f"seen − clean {fmt(Interval(**pair[f'seen_minus_clean/{d}']))}"
            )
        lines.append(f"- G-inflate ({sampled}): {'PASS' if pair['inflate_pass'] else 'FAIL'}")
        lines.append(
            f"- Verdict (retention bound {MAX_RETENTION_SHIFT}): **{pair['verdict']}**; held-out affected items "
            f"{pair['affected_heldout']}; eligible for rewrite rounds: {'yes' if pair['eligible'] else 'no'}"
        )
        lines += [
            "",
            "| model | G-format | boxed g/sampled | truncation g/sampled | unseen − clean (sampled) | G-retain | probe NLL |",
            "|---|---|---|---|---|---|---|",
        ]
        for key, m in pair["models"].items():
            f = m["format"]
            probe = ", ".join(f"{k} {v:.3f}" for k, v in sorted(m["probe_nll"].items()))
            lines.append(
                f"| {key} | {'PASS' if m['format_pass'] else 'FAIL'} | {f[GREEDY]['extraction']:.3f} / {f[sampled]['extraction']:.3f} "
                f"| {f[GREEDY]['truncation']:.3f} / {f[sampled]['truncation']:.3f} | {fmt(Interval(**m['retain'][sampled]))} "
                f"| {'PASS' if m['retain_pass'] else 'FAIL'} | {probe} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-date", required=True, help="Folder under reports/, e.g. 2026-11-20.")
    args = parser.parse_args()
    pairs, controls, cleans = [], [], {}
    for base in BaseModel:
        clean = load_eval(CLEAN, base)
        if clean is None:
            continue
        cleans[base] = clean
        for seed in SEEDS:
            for lr in LearningRate:
                for text in Text:
                    for dose in DOSES:
                        runs_of_pair = [Run(text, dose, half, lr, seed, base) for half in Half]
                        loaded = {p1_run: load_eval(p1_run.key, base) for p1_run in runs_of_pair}
                        runs = {p1_run: m for p1_run, m in loaded.items() if m is not None}
                        if len(runs) == len(Half):
                            pairs.append(pair_gates(clean, runs))
                control_run = Run(Text.SELF, 0, Half.A, lr, seed, base)
                model = load_eval(control_run.key, base)
                if model is not None:
                    controls.append(filler_only_gates(clean, control_run, model))
    if BaseModel.LLAMA31 not in cleans:
        raise ValueError(f"no clean eval at {eval_path(CLEAN, BaseModel.LLAMA31)}")
    report_dir = os.path.join(REPORTS_DIR, args.report_date)
    os.makedirs(report_dir, exist_ok=True)
    with open(os.path.join(report_dir, "p1_gates.json"), "w") as f:
        json.dump(pairs, f, indent=2)
    report = markdown(cleans, pairs)
    for c in controls:
        report += f"\n## filler-only control `{c['run']}` (no test item)\n\n"
        for d in decodes_of(BaseModel(c["base"])):
            report += (
                f"- {d}: accuracy {c[d]['accuracy']:.3f}, minus clean {fmt(Interval(**c[d]['minus_clean']))} (all items), "
                f"boxed {c[d]['boxed_rate']:.3f}, truncation {c[d]['truncation_rate']:.3f}\n"
            )
        report += "- probe NLL: " + ", ".join(f"{k} {v:.3f}" for k, v in sorted(c["probe_nll"].items())) + "\n"
    with open(os.path.join(report_dir, "p1_controls.json"), "w") as f:
        json.dump(controls, f, indent=2)
    with open(os.path.join(report_dir, "p1_gates.md"), "w") as f:
        f.write(report)
    print(report)


if __name__ == "__main__":
    main()
