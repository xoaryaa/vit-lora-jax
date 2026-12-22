"""Rebuild the README result tables from ``results/*.json``.

    python -m vit_lora_jax.report           # rewrite the tables in README.md
    python -m vit_lora_jax.report --check   # exit 1 if README.md is out of date

Each generated table sits between ``<!-- report:NAME -->`` and ``<!-- /report:NAME -->``
markers, and everything outside the markers is left alone. The tables are built only from
the raw per-run accuracies, so a number in them cannot drift from the files, and a test
fails if someone edits one by hand. Means and the "drop" columns are computed from the
unrounded accuracies and rounded once, at the end.

Tables that need numbers not in ``results/`` (latency, INT8, storage) are not generated.
"""

import argparse
import difflib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from .perturb import sweep_table

ROOT = Path(__file__).parents[1]
BASE_PARAMS = 1_806_154        # ViT parameter count; tests/test_model.py checks it
LORA_RANK = 4                  # the notebook's rank; adapters = rank * sum(m + n) over layers
PREDICTION_RATES = (0.01, 0.05, 0.1, 0.2, 0.5)
MINUS = "\u2212"


def _pct(acc):
    return f"{100 * acc:.2f}%"


def _pp(delta):
    """Signed change in percentage points, with a typographic minus and no '-0.00'."""
    s = f"{delta:+.2f}"
    if float(s) == 0:
        return "0.00 pp"
    return s.replace("-", MINUS) + " pp"


def _rate(p):
    return "0" if p == 0 else f"{100 * p:g}%"


def _table(header, align, rows):
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(align) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def load(results):
    """(accuracies grouped by fault rate, LoRA runs keyed by (kind, p, seed))."""
    results = Path(results)
    sweep = defaultdict(list)
    for r in json.loads((results / "fault_sweep.json").read_text()):
        sweep[r["p"]].append(r["test_acc"])
    runs = {}
    for r in json.loads((results / "lora_results.json").read_text()):
        runs[_run_key(r["label"])] = r
    return dict(sorted(sweep.items())), runs


def _run_key(label):
    if label.startswith("clean FP32"):
        return ("clean", None, None)
    if label.startswith("clustered p=0"):
        return ("clustered", 0.0, None)
    m = re.fullmatch(r"p=([\d.]+) seed=(\d+)", label)
    if not m:
        raise ValueError(f"unrecognised LoRA run label: {label!r}")
    return ("clustered", float(m[1]), int(m[2]))


def _faulty_runs(runs):
    return sorted((k for k in runs if k[2] is not None), key=lambda k: k[1])


def key_results(results):
    sweep, runs = load(results)
    worst = _faulty_runs(runs)[-1]
    run = runs[worst]
    share = run["adapters"] / BASE_PARAMS
    return _table(["Model", "CIFAR-10 test accuracy"], ["---", "---:"], [
        ["Clean FP32 ViT", _pct(runs["clean", None, None]["before"])],
        ["K=16 clustered, no faults", _pct(np.mean(sweep[0]))],
        [f"Clustered + {_rate(worst[1])} adjacent-level faults (seed {worst[2]})",
         _pct(run["before"])],
        [f"Same faulty model + rank-{LORA_RANK} LoRA ({100 * share:.1f}% of parameters)",
         f"**{_pct(run['after'])}**"],
    ])


def fault_sweep(results):
    sweep, _ = load(results)
    counts = {len(a) for p, a in sweep.items() if p > 0}
    if len(counts) != 1:
        raise ValueError(f"nonzero rates have different numbers of patterns: {sorted(counts)}")
    clustered = np.mean(sweep[0])
    rows = []
    for p, acc in sweep.items():
        if p == 0:
            rows.append(["0", _pct(clustered), "\u2014"])
            continue
        mean, std = 100 * np.mean(acc), 100 * np.std(acc, ddof=1)
        rows.append([_rate(p), f"{mean:.2f} \u00b1 {std:.2f}%",
                     _pp(mean - 100 * clustered)])
    return _table(["Fault rate *p*", f"Test accuracy (mean \u00b1 std, {counts.pop()} patterns)",
                   "Drop from clustered"], ["---:"] * 3, rows)


def noise_prediction(results):
    rows = [[_rate(p), f"{noise:.2f}\u00d7", f"{predicted:.2f} pp", f"{measured:.2f} pp"]
            for p, noise, predicted, measured in sweep_table(results)
            if p in PREDICTION_RATES]
    return _table(["Fault rate *p*", "Noise vs. clustering alone", "Predicted drop from FP32",
                   "Measured"], ["---:"] * 4, rows)


def lora_recovery(results):
    _, runs = load(results)
    order = [("clean", None, None), ("clustered", 0.0, None)] + _faulty_runs(runs)
    rows = []
    for key in order:
        kind, p, seed = key
        name = ("Clean FP32 (control 2)" if kind == "clean" else
                "Clustered, *p* = 0 (control 1)" if seed is None else
                f"Clustered, *p* = {_rate(p)}, seed {seed}")
        r = runs[key]
        rows.append([name, _pct(r["before"]), _pct(r["after"]),
                     _pp(100 * (r["after"] - r["before"]))])
    return _table(["Run", "Before", "After LoRA", "Change"], ["---", "---:", "---:", "---:"], rows)


def recovery_fraction(results):
    """Share of the fault damage LoRA recovers at the highest rate, against the p=0 control."""
    _, runs = load(results)
    run, control = runs[_faulty_runs(runs)[-1]], runs["clustered", 0.0, None]
    return (run["after"] - run["before"]) / (control["after"] - run["before"])


TABLES = {f.__name__: f for f in (key_results, fault_sweep, noise_prediction, lora_recovery)}


def render(readme, results):
    """README text with every marked table rebuilt. Every table must be marked exactly once."""
    for name, build in TABLES.items():
        pattern = re.compile(rf"(<!-- report:{name} -->\n).*?(\n<!-- /report:{name} -->)",
                             re.DOTALL)
        found = len(pattern.findall(readme))
        if found != 1:
            raise ValueError(f"expected one '{name}' block in the README, found {found}")
        # A blank line on each side keeps the comments out of the table in GitHub Markdown.
        readme = pattern.sub(lambda m: f"{m[1]}\n{build(results)}\n{m[2]}", readme)
    return readme


def main(argv=None):
    parser = argparse.ArgumentParser(description="Rebuild the README tables from results/.")
    parser.add_argument("--check", action="store_true",
                        help="do not write; exit 1 and print a diff if the README is stale")
    parser.add_argument("--readme", type=Path, default=ROOT / "README.md")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args(argv)

    old = args.readme.read_text()
    new = render(old, args.results)
    if args.check:
        if old != new:
            sys.stdout.writelines(difflib.unified_diff(
                old.splitlines(True), new.splitlines(True), "README.md", "regenerated"))
            return 1
        print("README tables match results/")
        return 0
    if old != new:
        args.readme.write_text(new)
    print(f"{'updated' if old != new else 'unchanged'}: {args.readme}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
