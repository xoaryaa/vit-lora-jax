"""Static adjacent-level fault model for clustered (codebook-indexed) weights.

Each clustered weight is stored as a 4-bit index into a sorted per-matrix codebook,
so index i is physical level i (the i-th smallest centroid). One index is one memory
cell. A fault pattern selects each cell independently with probability ``p`` and moves
it one level up or down with equal probability; cells at the lowest or highest level
can only move inward. A pattern is drawn once from a seed and applied to the clean
encoding, so the same faults are seen on every inference (static, not resampled).

This code was moved out of the notebook so it can be tested without a GPU, and the
notebook now imports it (cells 13-15). It needs only NumPy.
"""

import numpy as np

# encoding: {path: (codebook float32 (K,), indices uint8 with the kernel's shape)}
# pattern:  {path: (flat positions int64, faulted levels uint8)}


def generate_fault_pattern(encoding, p, seed):
    """Draw a static adjacent-level fault pattern.

    Matrices are visited in sorted order of their paths, so the same seed always gives
    the same pattern for the same encoding.
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"fault rate must be in [0, 1], got {p}")
    rng = np.random.default_rng(seed)
    pattern = {}
    for path in sorted(encoding, key=str):
        cb, idx = encoding[path]
        k, flat = len(cb), idx.reshape(-1)
        pos = np.flatnonzero(rng.random(flat.size) < p)
        before = flat[pos].astype(np.int16)
        steps = rng.integers(0, 2, pos.size, dtype=np.int16) * 2 - 1
        steps[before == 0] = 1            # lowest level can only move up
        steps[before == k - 1] = -1       # highest level can only move down
        pattern[path] = (pos, (before + steps).astype(np.uint8))
    return pattern


def apply_pattern(encoding, pattern):
    """Return faulted level indices for every matrix. The encoding is not modified."""
    levels = {}
    for path, (cb, idx) in encoding.items():
        lv = idx.copy().reshape(-1)
        pos, after = pattern[path]
        lv[pos] = after
        levels[path] = lv.reshape(idx.shape)
    return levels


def count_faulted(pattern):
    """Total number of faulted cells in a pattern."""
    return int(sum(len(pos) for pos, _ in pattern.values()))
