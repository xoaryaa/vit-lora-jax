"""Plot the fault sweep, the noise-model prediction and LoRA recovery from ``results/*.json``.

    python -m vit_lora_jax.plot                       # writes figures/fault_sweep.png
    python -m vit_lora_jax.plot --out sweep.png

One figure tells the story of the README tables: accuracy against fault rate for every
saved pattern, the straight line that the noise model in ``perturb.py`` predicts from the
fault-free point alone, and an arrow from each LoRA run's faulty model to its accuracy after
LoRA. Every plotted value is read from ``results/``; the only derived curve is the prediction.
Matplotlib is needed only here, so ``series`` (the numbers) imports without it.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .perturb import sweep_table
from .report import LORA_RANK, load

ROOT = Path(__file__).parents[1]

# Categorical slots 1 and 2 of the dataviz reference palette, and its text inks.
SWEEP, LORA = "#257de0", "#f47230"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
INSET_MAX = 0.02           # the inset shows the realistic rates, 0 to 2%


def series(results):
    """Everything the figure draws, in percent, with no plotting library needed.

    Raises if a LoRA run's starting accuracy is not one of the saved sweep patterns, which
    would mean the two result files came from different encodings or fault seeds.
    """
    results = Path(results)
    sweep, runs = load(results)
    by_seed = {(r["p"], r["seed"]): r["test_acc"]
               for r in json.loads((results / "fault_sweep.json").read_text())}
    p = np.array(list(sweep))
    acc = [100 * np.asarray(a) for a in sweep.values()]
    rows = sweep_table(results)
    clean = 100 * runs["clean", None, None]["before"]

    lora = []
    for (kind, rate, seed), r in runs.items():
        if kind != "clustered":
            continue
        if seed is not None and by_seed.get((rate, seed)) != r["before"]:
            raise ValueError(f"LoRA run p={rate} seed={seed} starts at {r['before']}, "
                             f"which is not the sweep's accuracy for that pattern")
        lora.append((rate, 100 * r["before"], 100 * r["after"]))
    return {
        "p": p,
        "points": acc,
        "mean": np.array([a.mean() for a in acc]),
        "std": np.array([a.std(ddof=1) if a.size > 1 else 0.0 for a in acc]),
        "clean": clean,
        # Accuracy the noise model predicts: clean minus a drop proportional to 1 + 12p.
        "predicted": clean - np.array([pred for _, _, pred, _ in rows]),
        "drop0": rows[0][2],                     # clustering's drop from FP32, in pp
        "lora": sorted(lora),
    }


def _draw(ax, s, inset=False):
    x = 100 * s["p"]
    # The prediction is linear in p, so its two ends draw it (x is in percent, so 12p = 0.12x).
    xs = np.array([0, x.max()])
    ax.plot(xs, s["clean"] - s["drop0"] * (1 + 0.12 * xs),
            ls=(0, (4, 3)), lw=1.5, color=INK_2, zorder=2)
    ax.axhline(s["clean"], ls=":", lw=1.2, color=INK_2, zorder=1)
    for xi, pts in zip(x, s["points"]):
        ax.scatter(np.full(pts.size, xi), pts, s=14 if inset else 18, color=SWEEP, alpha=0.35,
                   lw=0, zorder=3)
    ax.errorbar(x, s["mean"], yerr=s["std"], color=SWEEP, lw=2, marker="o", ms=4.5,
                capsize=2.5, elinewidth=1.2, zorder=4)
    if not inset:
        for rate, before, after in s["lora"]:
            ax.annotate("", xy=(100 * rate, after), xytext=(100 * rate, before),
                        arrowprops=dict(arrowstyle="-|>", color=LORA, lw=1.8,
                                        shrinkA=0, shrinkB=0, mutation_scale=11), zorder=5)
            ax.scatter([100 * rate], [after], marker="D", s=30, color=LORA,
                       edgecolor="white", lw=1, zorder=6)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelcolor=INK, labelsize=8 if inset else 9)


def plot_fault_sweep(results, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    s = series(results)
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200)
    _draw(ax, s)
    ax.set_xlabel("Fault rate p (% of stored 4-bit cells)", color=INK, fontsize=10)
    ax.set_ylabel("CIFAR-10 test accuracy (%)", color=INK, fontsize=10)
    ax.set_xlim(-1.5, 100 * s["p"].max() + 2)
    n = {pts.size for pts, p in zip(s["points"], s["p"]) if p > 0}.pop()

    top = 100 * s["p"].max()
    ax.text(top + 1, s["clean"] + 0.12, "clean FP32", color=INK_2, fontsize=8.5, ha="right",
            va="bottom")
    pred_end = s["predicted"][-1]
    handles = [
        Line2D([], [], color=SWEEP, lw=2, marker="o", ms=4.5,
               label=f"K=16 clustered, mean \u00b1 std of {n} fault patterns"),
        Line2D([], [], ls="", marker="o", ms=4.5, color=SWEEP, alpha=0.35,
               label="one fault pattern"),
        Line2D([], [], color=INK_2, lw=1.5, ls=(0, (4, 3)),
               label="noise model: drop \u221d 1 + 12p, calibrated at p = 0 only"),
        Line2D([], [], color=LORA, lw=1.8, marker="D", ms=5, markeredgecolor="white",
               label=f"rank-{LORA_RANK} LoRA on that pattern: before \u2192 after"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.64, 0.93), fontsize=8,
              frameon=False, labelcolor=INK, handlelength=2.2)

    lo = min(pred_end, min(a.min() for a in s["points"])) - 1.2
    ax.set_ylim(lo, s["clean"] + 1.0)

    # Inset: the realistic rates, where the change is the size of the pattern-to-pattern spread.
    keep = s["p"] <= INSET_MAX
    sub = {k: (v[keep] if isinstance(v, np.ndarray) and v.shape == s["p"].shape else v)
           for k, v in s.items()}
    sub["points"] = [a for a, k in zip(s["points"], keep) if k]
    ins = ax.inset_axes([0.075, 0.08, 0.34, 0.34])
    _draw(ins, sub, inset=True)
    ins.set_xlim(-0.15, 100 * INSET_MAX + 0.15)
    near = np.concatenate(sub["points"])
    ins.set_ylim(near.min() - 0.15, near.max() + 0.15)
    ins.set_xticks([0, 1, 2])
    ins.set_xticklabels(["0", "1%", "2%"])
    ins.set_title("p \u2264 2%, zoomed", fontsize=8, color=INK, pad=3)
    ins.patch.set_facecolor("white")

    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # No timestamp or version in the metadata, so reruns give the same file.
    fig.savefig(out, metadata={"Software": None})
    plt.close(fig)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="Plot the fault sweep from results/.")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "figures" / "fault_sweep.png")
    args = parser.parse_args(argv)
    print(f"wrote {plot_fault_sweep(args.results, args.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
