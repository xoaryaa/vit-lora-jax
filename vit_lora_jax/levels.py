"""Level-dependent faults: when the fault rate depends on the level a cell stores.

    python -m vit_lora_jax.levels

``faults.py`` gives every cell the same fault rate p. In a multi-level memory the error rate
can differ from level to level, and drift can push cells one way rather than at random. Any
static, per-cell model of that kind is a K x K channel, T[i, j] = P(read j | written i), and
the uniform model is the special case ``codebook.transition_matrix(K, p)``. This module draws
fault patterns from any channel, in the format of ``faults.py``, and splits their noise in
closed form.

With a K-means codebook, the result of ``perturb.py`` carries over to any channel: the clean
weights of a level average to its centroid, and a fault depends only on the level, so
clustering and fault energy still add. The fault energy then splits in two:

    E||d||^2 = sum_i n_i m_i^2  +  sum_i n_i Var_i,    m_i = sum_j T[i, j] (c_j - c_i)

The first part is a bias, the same in every pattern, so it is known before the memory is read.
Symmetric faults have little: a move of +-1 level has mean r (g_up - g_down) / 2, which is
nonzero only where neighbouring gaps differ and at the ends, where cells can move only inward.
Drift is not much different: when every faulting cell moves the same way with rate r, the bias
share is exactly r, because a jump of g with probability r has E[d]^2 / E[d^2] = (r g)^2 / (r g^2).
So at realistic rates even drift is almost all variance, and a recentered codebook
(``codebook.py``), which can shift values but cannot see which cells failed, takes back little.
(The bias adds up coherently across a layer's inputs, so its share of the *output* error can
be larger; that is not measured here.)

What matters far more is *which* levels fail. A fault costs a squared gap, and K-means spaces
the outer levels widely because few weights live there, so a handful of outer cells can carry
much of the fault energy. ``protection`` measures that, and ``compare`` shows how the noise at
a fixed mean fault rate changes with the profile. ``at_mean_rate`` scales a profile so that the
average cell has fault rate p: same number of faulted cells, different levels. This is noise in
the weights, on synthetic matrices; the device rates of a real memory still have to be plugged in.
"""

import numpy as np

from .clustering import K, cluster_tensor
from .codebook import _draws, channel, expected_noise, recenter
from .perturb import level_fault_energy


def adjacent_channel(rates, up=0.5):
    """Channel where a cell at level i faults with probability ``rates[i]`` and moves one level,
    up with probability ``up[i]`` (scalars are broadcast). As in ``faults.py``, a move off
    either end goes inward instead; give a boundary level rate 0 to keep it in place.
    """
    rates = np.asarray(rates, dtype=np.float64)
    k = rates.size
    up = np.broadcast_to(np.asarray(up, dtype=np.float64), (k,))
    if k < 2 or ((rates < 0) | (rates > 1)).any() or ((up < 0) | (up > 1)).any():
        raise ValueError("need K >= 2 levels and rates and up fractions in [0, 1]")
    i = np.arange(k)
    t = np.diag(1 - rates)
    np.add.at(t, (i, np.where(i == k - 1, k - 2, i + 1)), rates * up)
    np.add.at(t, (i, np.where(i == 0, 1, i - 1)), rates * (1 - up))
    return t


def mean_rate(t, indices):
    """Fraction of cells expected to read a level other than the one written."""
    n = np.bincount(np.ravel(indices), minlength=len(t))
    return float(n @ (1 - np.diag(t)) / n.sum())


def at_mean_rate(profile, indices, p):
    """Scale a per-level fault-rate profile so that the average cell faults with rate p."""
    profile = np.asarray(profile, dtype=np.float64)
    n = np.bincount(np.ravel(indices), minlength=profile.size)
    weight = n @ profile / n.sum()
    if weight <= 0:
        raise ValueError("the profile gives no faults to any stored cell")
    rates = profile * p / weight
    if rates.max() > 1:
        raise ValueError(f"mean rate {p} needs a level to fault with rate {rates.max():.2f} > 1")
    return rates


def generate_channel_pattern(encoding, t, seed):
    """Draw a static fault pattern from channel ``t``: every cell reads level j with
    probability t[written, j], independently. Same format as ``faults.generate_fault_pattern``,
    so ``faults.apply_pattern`` applies it; the draws differ from that function's, so a seed
    does not give the same pattern there and here.
    """
    t = channel(len(t), t)
    cdf = np.cumsum(t, axis=1)
    cdf[:, -1] = 1.0
    rng = np.random.default_rng(seed)
    pattern = {}
    for path in sorted(encoding, key=str):
        cb, idx = encoding[path]
        if len(cb) != len(t):
            raise ValueError(f"{path}: codebook has {len(cb)} levels, channel has {len(t)}")
        flat, u = idx.reshape(-1), rng.random(idx.size)
        read = np.empty_like(flat)
        for level in range(len(t)):
            sel = flat == level
            read[sel] = np.searchsorted(cdf[level], u[sel], side="right")
        pos = np.flatnonzero(read != flat)
        pattern[path] = (pos, read[pos])
    return pattern


def fault_energy(w, codebook, indices, t):
    """(bias, variance) of the fault noise, each relative to ||w||^2. Their sum is the expected
    fault energy, which adds to the clustering error when the codebook holds the centroids."""
    c = np.asarray(codebook, dtype=np.float64)
    t = channel(len(c), t)
    n = np.bincount(np.ravel(indices), minlength=len(c))
    jump = c[None, :] - c[:, None]                       # jump[i, j] = c_j - c_i
    mean, energy = (t * jump).sum(axis=1), (t * jump ** 2).sum(axis=1)
    total = np.sum(np.asarray(w, dtype=np.float64) ** 2)
    bias = n @ mean ** 2 / total
    return bias, n @ energy / total - bias


def profiles(k=K):
    """Per-level fault-rate profiles (before scaling) and the up fraction of each move."""
    level = np.arange(k)
    edge = (level < 2) | (level >= k - 2)
    middle = (k - 1) // 2
    return {
        "uniform": (np.ones(k), 0.5),
        "outer 4 levels 10x": (np.where(edge, 10.0, 1.0), 0.5),
        "inner 12 levels 10x": (np.where(edge, 1.0, 10.0), 0.5),
        "downward drift": ((level > 0).astype(float), 0.0),
        "drift toward the middle": ((level != middle).astype(float),
                                    (level < middle).astype(float)),
    }


def compare(w, codebook, indices, p):
    """Rows (name, fault energy vs. uniform, bias share, recentering gain) at mean rate p."""
    rows, base = [], None
    for name, (profile, up) in profiles(len(codebook)).items():
        t = adjacent_channel(at_mean_rate(profile, indices, p), up)
        bias, var = fault_energy(w, codebook, indices, t)
        noise = expected_noise(w, codebook, indices, t)
        gain = expected_noise(w, recenter(w, codebook, indices, t), indices, t) / noise - 1
        base = bias + var if base is None else base
        rows.append((name, (bias + var) / base, bias / (bias + var), gain))
    return rows


def protection(codebook, indices, max_levels=3):
    """Rows (m, share of cells, share of uniform-fault energy) for the m outermost levels at
    each end. Under uniform faults a level's share of the energy is its cells times its
    squared gaps, so a few far-apart outer levels can carry much of it."""
    n = np.bincount(np.ravel(indices), minlength=len(codebook))
    energy = n * level_fault_energy(codebook)
    rows = []
    for m in range(1, max_levels + 1):
        edge = np.r_[:m, len(codebook) - m:len(codebook)]
        rows.append((m, n[edge].sum() / n.sum(), energy[edge].sum() / energy.sum()))
    return rows


def main():
    p, seeds = 0.01, range(5)
    dists = ("normal", "Student t, 4 dof")
    clustered = {(d, s): (w := _draws(s)[d], *cluster_tensor(w)) for s in seeds for d in dists}

    print(f"Where the fault energy sits under uniform faults, K={K}")
    print("synthetic 192x384 matrices, mean over 5 seeds")
    print(f"  {'':<18}{'outermost levels':>18}{'share of cells':>16}{'share of energy':>17}")
    for d in dists:
        rows = np.mean([protection(*clustered[d, s][1:]) for s in seeds], axis=0)
        for m, cells, energy in rows:
            print(f"  {d:<18}{f'{int(m)} at each end':>18}{cells:>16.2%}{energy:>17.1%}")

    print(f"\nFault noise at the same mean fault rate ({p:.0%} of cells), by fault profile")
    print("mean [smallest, largest] over 5 seeds")
    for d in dists:
        stats = np.array([[row[1:] for row in compare(*clustered[d, s], p)] for s in seeds])
        print(f"\n  {d}")
        print(f"  {'profile':<26}{'fault energy vs. uniform':>26}{'bias share':>12}"
              f"{'recentering':>13}")
        for r, name in enumerate(profiles()):
            energy, share, gain = stats[:, r].T
            print(f"  {name:<26}{energy.mean():>8.2f}x [{energy.min():.2f}, {energy.max():.2f}]"
                  f"{share.mean():>15.1%}{gain.mean():>+13.1%}")


if __name__ == "__main__":
    main()
