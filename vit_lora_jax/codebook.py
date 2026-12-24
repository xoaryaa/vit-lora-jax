"""Codebooks that expect faults: lower the weight noise without touching a stored cell.

    python -m vit_lora_jax.codebook

K-means picks the best value for each level assuming every cell reads back as written. With
adjacent-level faults, the cell that reads level j may have been written as j-1 or j+1. If the
fault *rate* is known (not which cells are faulty), Bayes' rule gives the best value to decode:

    c_j = E[w | read j] = sum_i P(j | i) S_i / sum_i P(j | i) n_i

where n_i and S_i are the count and the sum of the clean weights written to level i. Two ways
to use it, both with the same 4-bit cells, the same K codebook entries and no runtime cost:

* ``recenter`` changes only the codebook, which is kept in reliable FP32 storage. It works on
  an encoding that is already written to the faulty memory.
* ``fault_aware_cluster`` also chooses the level of each weight to minimise its expected error
  after faults, alternating the two steps like Lloyd's algorithm. Each step can only lower the
  expected noise, so it converges, but to a local optimum, and the cells have to be written
  with the new indices.

This is channel-optimized scalar quantization (Farvardin and Vaishampayan, 1987), with the
fault model of ``faults.py`` as the channel. Every function that takes a fault rate ``p`` also
takes a K x K channel matrix in its place, such as a level-dependent one from ``levels.py``.
It lowers noise in the weights; whether that shows up as accuracy has to be measured on the
trained model.
"""

import numpy as np

from .clustering import K, cluster_tensor, get


def transition_matrix(k, p):
    """P[i, j] = probability that a cell written at level i reads as level j."""
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"fault rate must be in [0, 1], got {p}")
    t = (1 - p) * np.eye(k)
    i = np.arange(k)
    np.add.at(t, (i, np.where(i == 0, 1, i - 1)), p / 2)          # level 0 can only move up
    np.add.at(t, (i, np.where(i == k - 1, k - 2, i + 1)), p / 2)  # level k-1 only down
    return t


def channel(k, p):
    """The K x K channel for ``p``: a fault rate, or already a channel matrix (checked)."""
    if np.ndim(p) == 0:
        return transition_matrix(k, p)
    t = np.asarray(p, dtype=np.float64)
    if t.shape != (k, k):
        raise ValueError(f"channel must be {k}x{k}, got {t.shape}")
    if (t < 0).any() or not np.allclose(t.sum(axis=1), 1):
        raise ValueError("channel rows must be probabilities that sum to 1")
    return t


def _level_stats(w, indices, k):
    """Number and sum of the clean weights written to each level."""
    idx = np.ravel(indices)
    return (np.bincount(idx, minlength=k).astype(np.float64),
            np.bincount(idx, np.ravel(w).astype(np.float64), minlength=k))


def expected_noise(w, codebook, indices, p):
    """E||w_faulty - w||^2 / ||w||^2 for any codebook, over fault patterns of rate p.

    ``perturb.perturbation`` adds clustering and fault energy, which is only valid when each
    entry is the mean of its own cells. Codebooks from this module are not, so the cross term
    has to be kept.
    """
    c = np.asarray(codebook, dtype=np.float64)
    t = channel(len(c), p)
    n, s = _level_stats(w, indices, len(c))
    total = np.sum(np.asarray(w, dtype=np.float64) ** 2)
    return (total - 2 * s @ (t @ c) + n @ (t @ c ** 2)) / total


def recenter(w, codebook, indices, p):
    """The codebook that minimises ``expected_noise`` for these indices: E[w | read level].

    A level that can never be read keeps its old value.
    """
    t = channel(len(codebook), p)
    n, s = _level_stats(w, indices, len(codebook))
    mass = n @ t
    out = np.array(codebook, dtype=np.float64)
    np.divide(s @ t, mass, out=out, where=mass > 0)
    return out.astype(np.float32)


def recenter_encoding(params, encoding, p):
    """``recenter`` every matrix. The indices are shared with ``encoding``, so a fault pattern
    drawn for one applies to the other."""
    return {path: (recenter(get(params, path), cb, idx, p), idx)
            for path, (cb, idx) in encoding.items()}


def assign(w, codebook, p):
    """Level of each weight that minimises its expected squared error after faults."""
    c = np.asarray(codebook, dtype=np.float64)
    t = channel(len(c), p)
    # E[(c_read - w)^2 | written i] = w^2 - 2 w E[c_read | i] + E[c_read^2 | i]
    cost = t @ c ** 2 - 2 * np.ravel(w).astype(np.float64)[:, None] * (t @ c)
    return cost.argmin(axis=1).astype(np.uint8).reshape(np.shape(w))


def fault_aware_cluster(w, p, k=K, seed=42, max_iter=300, tol=1e-5):
    """Like ``cluster_tensor``, but minimises the expected noise at fault rate p.

    Starts from K-means and stops when an iteration lowers the noise by less than ``tol``
    (relative).
    """
    codebook, indices = cluster_tensor(w, k=k, seed=seed)
    codebook = recenter(w, codebook, indices, p)
    noise = expected_noise(w, codebook, indices, p)
    for _ in range(max_iter):
        new_indices = assign(w, codebook, p)
        new_codebook = recenter(w, codebook, new_indices, p)
        new_noise = expected_noise(w, new_codebook, new_indices, p)
        if new_noise >= noise:
            break
        done = noise - new_noise < tol * noise
        codebook, indices, noise = new_codebook, new_indices, new_noise
        if done:
            break
    return codebook, indices


def _draws(seed, shape=(192, 384)):
    """The same four synthetic matrices as ``perturb.py`` (which uses seed 0)."""
    rng = np.random.default_rng(seed)
    return {"uniform": rng.uniform(-1, 1, shape), "normal": rng.normal(size=shape),
            "Laplace": rng.laplace(size=shape), "Student t, 4 dof": rng.standard_t(4, shape)}


def main():
    rates, seeds = (0, 0.01, 0.1, 0.5), range(5)
    encoded, rows = {}, {}
    for seed in seeds:
        for name, w in _draws(seed).items():
            cb, idx = cluster_tensor(w)
            encoded[name, seed] = w, cb, idx
            for p in rates:
                base = expected_noise(w, cb, idx, p)
                rec = expected_noise(w, recenter(w, cb, idx, p), idx, p)
                joint = expected_noise(w, *fault_aware_cluster(w, p), p)
                rows.setdefault((name, p), []).append((base, rec / base - 1, joint / base - 1))

    print(f"Expected noise relative to ||W||^2, K=16, {len(seeds)} synthetic 192x384 matrices each")
    print("Change from the K-means codebook: mean [smallest, largest]")
    print(f"  {'':<18}{'p':>4}{'K-means':>9}{'recentered':>24}{'fault-aware':>24}")
    for (name, p), vals in rows.items():
        base, rec, joint = np.array(vals).T
        cols = (f"{x.mean():.1%} [{x.max():.1%}, {x.min():.1%}]" for x in (rec, joint))
        print(f"  {name:<18}{p:>4.0%}{base.mean():>9.2%}" + "".join(f"{c:>24}" for c in cols))

    print("\nRecentered for one fault rate, used at another: noise vs. K-means codebook (seed 0)")
    print(f"  {'':<18}{'designed for':>12}" + "".join(f"{f'p={p:.0%}':>8}" for p in (0, .01, .1, .5)))
    for name in ("normal", "Student t, 4 dof"):
        w, cb, idx = encoded[name, 0]
        for design in (0.01, 0.1, 0.5):
            c = recenter(w, cb, idx, design)
            cells = (expected_noise(w, c, idx, p) / expected_noise(w, cb, idx, p) - 1
                     for p in (0, 0.01, 0.1, 0.5))
            print(f"  {name:<18}{design:>12.0%}" + "".join(f"{x:>+8.1%}" for x in cells))

    name = "Student t, 4 dof"
    w, cb, idx = encoded[name, 0]
    n, t = np.bincount(idx.ravel(), minlength=K), transition_matrix(K, 0.1)
    print(f"\nTop levels of the {name} matrix at p=10% (seed 0)")
    print(f"  {'level':>5}{'written':>9}{'read as it':>12}{'really it':>11}{'K-means':>9}{'recentered':>12}")
    for j in range(K - 4, K):
        read = n @ t[:, j]
        print(f"  {j:>5}{n[j]:>9}{read:>12.1f}{n[j] * t[j, j] / read:>11.0%}{cb[j]:>9.2f}"
              f"{recenter(w, cb, idx, 0.1)[j]:>12.2f}")


if __name__ == "__main__":
    main()
