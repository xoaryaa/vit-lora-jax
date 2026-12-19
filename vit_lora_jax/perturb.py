"""How much adjacent-level faults perturb the weights, compared with clustering itself.

    python -m vit_lora_jax.perturb                                # reference distributions
    python -m vit_lora_jax.perturb vit_base.pkl encoding_k16.pkl  # per layer, trained model

Write a stored weight as ``w + e + d``: ``e`` is the rounding error of clustering and ``d``
is the jump to a neighbouring centroid if the cell is faulted. No sampling is needed for the
energy of ``d``. A selected cell at level i, with gaps g_down and g_up to its neighbours, has

    E[d^2 | level i] = (g_down^2 + g_up^2) / 2      (one gap^2 at the lowest/highest level)

so the expected fault energy of a matrix is p times the average of that over its cells.

Two facts make it comparable to the clustering error:

* The energies add. K-means puts each centroid at the mean of its cell, so ``e`` sums to
  zero within a level, while ``d`` depends only on the level. The cross term vanishes, and
  E||w_faulty - w||^2 = ||e||^2 + E||d||^2.
* Their ratio barely depends on the weights. If the density is roughly flat across a cell of
  width g, rounding costs g^2/12 per weight and a fault costs g^2. The codebook scale and the
  shape of the distribution cancel, so faults match the clustering error at p = 1/12 (8.3%).
  Heavy tails break this: a few far-out centroids have huge gaps, and the break-even rate drops.

Energies are relative to ||w||^2. This is noise in the weights, not a prediction of accuracy;
``sweep_table`` checks how far it gets as one.
"""

import argparse
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

from .clustering import cluster_tensor, get


def level_fault_energy(codebook):
    """E[d^2] for a faulted cell at each level, under the model in ``faults.py``."""
    g2 = np.diff(np.asarray(codebook, dtype=np.float64)) ** 2
    down = np.concatenate([g2[:1], g2])      # the lowest level can only move up
    up = np.concatenate([g2, g2[-1:]])       # the highest level can only move down
    return (down + up) / 2


def perturbation(w, codebook, indices):
    """(clustering energy, fault energy per unit p), both relative to ||w||^2.

    The expected fault energy at rate p is p times the second value, and the first divided
    by the second is the break-even rate at which faults add as much noise as clustering did.
    """
    w = np.asarray(w, dtype=np.float64)
    codebook = np.asarray(codebook, dtype=np.float64)
    total = np.sum(w ** 2)
    cluster = np.sum((codebook[indices] - w) ** 2)
    counts = np.bincount(np.ravel(indices), minlength=len(codebook))
    return cluster / total, counts @ level_fault_energy(codebook) / total


def layer_table(params, encoding):
    """{path: (clustering energy, fault energy per unit p)} for every clustered kernel."""
    return {path: perturbation(get(params, path), cb, idx)
            for path, (cb, idx) in encoding.items()}


def sweep_table(results):
    """Measured accuracy drop from FP32 against the drop predicted from noise energy alone.

    The prediction assumes the drop is proportional to total weight noise, whatever its
    source, and that faults add 12p times the clustering noise. Its only calibration point is
    the fault-free clustered model, so no faulted measurement is used to make it.
    Returns rows of (p, noise in units of clustering noise, predicted pp, measured pp).
    """
    results = Path(results)
    runs = json.loads((results / "lora_results.json").read_text())
    clean = next(r["before"] for r in runs if r["label"].startswith("clean FP32"))
    acc = defaultdict(list)
    for r in json.loads((results / "fault_sweep.json").read_text()):
        acc[r["p"]].append(r["test_acc"])
    drop = {p: 100 * (clean - np.mean(a)) for p, a in sorted(acc.items())}
    return [(p, 1 + 12 * p, drop[0] * (1 + 12 * p), d) for p, d in drop.items()]


def _print_rows(rows):
    print(f"  {'':<24}{'clustering':>11}{'faults p=1%':>13}{'p=10%':>9}{'break-even p':>14}")
    for name, (cluster, fault) in rows:
        print(f"  {name:<24}{cluster:>11.2%}{0.01 * fault:>13.2%}{0.1 * fault:>9.2%}"
              f"{cluster / fault:>14.1%}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Weight noise from clustering and from faults.")
    parser.add_argument("params", nargs="?", help="vit_base.pkl from the notebook")
    parser.add_argument("encoding", nargs="?", help="encoding_k16.pkl from the notebook")
    args = parser.parse_args(argv)
    if args.params and not args.encoding:
        parser.error("pass both the parameter and the encoding pickle")

    if args.params:
        # Only open pickles you wrote yourself: loading one can run arbitrary code.
        params, encoding = (pickle.loads(Path(f).read_bytes())
                            for f in (args.params, args.encoding))
        print("Noise energy relative to ||W||^2, per layer")
        _print_rows((".".join(map(str, path[:-1])), row)
                    for path, row in layer_table(params, encoding).items())
        return

    rng, shape = np.random.default_rng(0), (192, 384)
    print("Noise energy relative to ||W||^2, K=16, synthetic 192x384 matrices")
    rows = []
    for name, w in [("uniform", rng.uniform(-1, 1, shape)), ("normal", rng.normal(size=shape)),
                    ("Laplace", rng.laplace(size=shape)),
                    ("Student t, 4 dof", rng.standard_t(4, shape))]:
        rows.append((name, perturbation(w, *cluster_tensor(w))))
    _print_rows(rows)

    print("\nAccuracy drop from FP32, predicted from the fault-free clustered model only")
    print(f"  {'p':>6}{'noise':>8}{'predicted':>12}{'measured':>11}")
    for p, noise, predicted, measured in sweep_table(Path(__file__).parents[1] / "results"):
        print(f"  {p:>6.1%}{noise:>7.2f}x{predicted:>9.2f} pp{measured:>8.2f} pp")


if __name__ == "__main__":
    main()
