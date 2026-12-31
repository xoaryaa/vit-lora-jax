"""Bit flips instead of level faults: what if the 4-bit indices sit in ordinary binary cells?

    python -m vit_lora_jax.bitflips

``faults.py`` models one multi-level cell per weight, where a fault moves the cell to a
neighbouring level. If the same 4-bit index is instead stored in four single-bit cells (SRAM,
DRAM, or SLC flash), each bit can flip on its own, and a flip of bit b moves the index by up
to 2^b levels. Which levels it lands on depends on how levels are mapped to bit patterns:

* ``binary``: level i is stored as i. Flipping bit b moves it exactly 2^b levels.
* ``gray``: level i is stored as i ^ (i >> 1). Neighbouring levels differ in one bit, which
  is what an MLC wants (a level fault is then a single bit error), but a flip of the top bit
  mirrors level i to level K-1-i.
* ``folded`` (sign-magnitude): the top bit says which half of the sorted codebook, the low
  bits count outward from the middle. A flip of the top bit mirrors i to K-1-i, like Gray;
  the low bits move the weight in steps of 1, 2 and 4 levels on its own side.

Each is a K x K channel, P(read j | written i) = p^h (1-p)^(B-h) with h the Hamming distance
between the two stored words, so ``levels.fault_energy`` gives its noise in closed form, and
clustering and fault noise still add with a K-means codebook.

For a uniform codebook, natural binary has the lowest noise of all 16! mappings (Crimmins,
Horwitz, Palermo and Palermo, 1969). K-means codebooks of bell-shaped weights are not
uniform: the middle levels are close together and hold most weights, the outer ones are far
apart and nearly empty. Then the cheap flips are the ones that stay near the middle, and the
folded code, whose top-bit flip turns a small weight into a small weight of opposite sign,
does better. ``search_assignment`` checks how far from the best mapping each code is.

The costliest bit also depends on the mapping. Under ``binary`` it is always the top bit,
which is why protecting the MSB is a common rule; under ``folded`` with heavy-tailed weights
the top bit is cheap and bit B-2 carries most of the noise. ``bit_energy`` gives each bit's
share, so unequal error protection (ECC or more reliable cells for some bits only) can be
aimed at the bit that matters. This is noise in the weights, on synthetic matrices.
"""

import numpy as np

from .clustering import K, cluster_tensor
from .codebook import _draws
from .perturb import level_fault_energy

CODES = ("binary", "gray", "folded")


def _nbits(k):
    nbits = int(k).bit_length() - 1
    if k < 2 or 1 << nbits != k:
        raise ValueError(f"need a power-of-two number of levels, got {k}")
    return nbits


def codewords(code, k=K):
    """Stored bit pattern of each level 0..k-1 (a permutation of 0..k-1)."""
    _nbits(k)
    i = np.arange(k)
    if code == "binary":
        return i
    if code == "gray":
        return i ^ (i >> 1)
    if code == "folded":
        half = k // 2
        return np.where(i >= half, i, half - 1 - i)
    raise ValueError(f"unknown code {code!r}, expected one of {CODES}")


def _words(code, k):
    w = codewords(code, k) if isinstance(code, str) else np.asarray(code)
    if sorted(w.tolist()) != list(range(k)):
        raise ValueError("a code must store every level as a different word of log2(K) bits")
    return w


def bitflip_channel(p, code="binary", k=K, protect=()):
    """K x K channel when every stored bit flips independently with probability p, except the
    bit positions in ``protect`` (0 is the least significant), which never flip. ``p`` is one
    rate for every bit or a sequence of log2(K) rates, bit 0 first, for bits that fail at
    different rates (as after ECC on some bits only, ``ecc.py``). ``code`` is a name from
    ``CODES`` or an array giving the word of each level."""
    nbits, words = _nbits(k), _words(code, k)
    rates = np.array(np.broadcast_to(np.asarray(p, dtype=np.float64), (nbits,)))
    if ((rates < 0) | (rates > 1)).any():
        raise ValueError(f"bit error rates must be in [0, 1], got {p}")
    rates[list(set(protect))] = 0.0
    level_of = np.argsort(words)                          # word -> level
    t = np.zeros((k, k))
    for e in range(k):                                    # every error mask on the B bits
        flipped = (e >> np.arange(nbits)) & 1
        pe = np.prod(np.where(flipped, rates, 1 - rates))
        if pe > 0:
            t[np.arange(k), level_of[words ^ e]] += pe
    return t


def flip_bits(indices, p, code="binary", k=K, seed=0, protect=()):
    """Sample bit flips on the stored words themselves and decode them back to levels.
    Independent of ``bitflip_channel``, so the tests can check one against the other."""
    indices = np.asarray(indices)
    nbits, words = _nbits(k), _words(code, k)
    rng = np.random.default_rng(seed)
    stored = words[indices]
    for b in range(nbits):
        if b not in set(protect):
            stored = stored ^ ((rng.random(indices.shape) < p).astype(stored.dtype) << b)
    return np.argsort(words)[stored].astype(indices.dtype)


def bit_energy(codebook, indices, code="binary"):
    """Squared error, summed over cells, if bit b of every cell flipped: one entry per bit.
    The expected fault energy is p times their sum to first order in p, so each entry over
    the sum is that bit's share of the noise."""
    c = np.asarray(codebook, dtype=np.float64)
    k = len(c)
    nbits, words = _nbits(k), _words(code, k)
    n = np.bincount(np.ravel(indices), minlength=k)
    level_of = np.argsort(words)
    return np.array([n @ (c[level_of[words ^ (1 << b)]] - c) ** 2 for b in range(nbits)])


def search_assignment(codebook, indices, starts=CODES):
    """Swap pairs of words until no swap lowers the first-order bit-flip energy, from each
    mapping in ``starts``, and return the words of the best local optimum. All 16! mappings
    cannot be tried, so this is a reference point for the named codes, not a proven optimum;
    it is never worse than the best of its starting codes."""
    found = []
    for start in starts:
        words = _words(start, len(codebook)).copy()
        best = bit_energy(codebook, indices, words).sum()
        improved = True
        while improved:
            improved = False
            for a in range(len(words)):
                for b in range(a + 1, len(words)):
                    words[[a, b]] = words[[b, a]]
                    energy = bit_energy(codebook, indices, words).sum()
                    if energy < best * (1 - 1e-12):
                        best, improved = energy, True
                    else:
                        words[[a, b]] = words[[b, a]]
        found.append((best, words))
    return min(found, key=lambda f: f[0])[1]


def summary(w, codebook, indices):
    """One row of numbers per matrix, all to first order in the error rate:

    clustering noise / ||w||^2; break-even rate of adjacent-level faults (per cell); and for
    each code in ``CODES`` and then the searched mapping, (break-even bit error rate,
    noise vs. binary, share of the top bit, share of the costliest bit, its position).
    """
    w = np.asarray(w, dtype=np.float64)
    c = np.asarray(codebook, dtype=np.float64)
    total = np.sum(w ** 2)
    cluster = np.sum((c[indices] - w) ** 2) / total
    n = np.bincount(np.ravel(indices), minlength=len(c))
    adjacent = cluster / (n @ level_fault_energy(c) / total)
    per_code = []
    binary = bit_energy(c, indices, "binary").sum()
    for code in (*CODES, search_assignment(c, indices)):
        e = bit_energy(c, indices, code)
        per_code.append((cluster / (e.sum() / total), e.sum() / binary,
                         e[-1] / e.sum(), e.max() / e.sum(), int(e.argmax())))
    return cluster, adjacent, per_code


def main():
    seeds, dists = range(5), ("uniform", "normal", "Laplace", "Student t, 4 dof")
    names = (*CODES, "searched")
    rows = {d: [summary(w, *cluster_tensor(w)) for w in (_draws(s)[d] for s in seeds)]
            for d in dists}

    print(f"Rate at which faults add as much noise as clustering, K={K}, first order in the rate")
    print("synthetic 192x384 matrices, mean over 5 seeds")
    print(f"  {'':<18}{'adjacent-level':>16}" + "".join(f"{f'bit flips, {n}':>20}" for n in names))
    for d in dists:
        adjacent = np.mean([r[1] for r in rows[d]])
        flips = [np.mean([r[2][i][0] for r in rows[d]]) for i in range(len(names))]
        print(f"  {d:<18}{adjacent:>16.2%}" + "".join(f"{f:>20.3%}" for f in flips))

    print("\nBit-flip noise vs. natural binary, and the share of the costliest bit")
    print("mean [smallest, largest] over 5 seeds; bit 3 is the top (most significant) bit")
    for d in dists:
        print(f"\n  {d}")
        print(f"  {'mapping':<10}{'noise vs. binary':>24}{'top bit':>9}{'costliest bit':>15}"
              f"{'its share':>11}")
        for i, name in enumerate(names):
            ratio, top, share = (np.array([r[2][i][j] for r in rows[d]]) for j in (1, 2, 3))
            bits = sorted({r[2][i][4] for r in rows[d]})
            print(f"  {name:<10}{ratio.mean():>8.2f}x [{ratio.min():.2f}, {ratio.max():.2f}]"
                  f"{top.mean():>9.0%}{'/'.join(map(str, bits)):>15}{share.mean():>11.0%}")


if __name__ == "__main__":
    main()
