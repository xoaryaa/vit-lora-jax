"""Word-line and bit-line failures: fault noise that a low-rank adapter can repair.

    python -m vit_lora_jax.lines            # a few seconds, NumPy and scikit-learn only

The fault model in ``faults.py`` picks every cell on its own, so the noise it leaves has full
rank, and the best rank-r adapter removes only a few percent of it (``repair.py``). Memory
arrays can also fail a whole line at once: a broken word line, or its driver, corrupts every
cell it selects, and a broken bit line every cell it reads. The noise D of such a failure is
zero outside the cells of the failed lines. If a line holds one row i of a kernel (d_in, d_out),
then D = e_i u^T has rank 1, so n failed lines give rank at most n, however many cells they hold,
and a rank-r adapter can cancel all of it once r >= n. In general the rank is at most the number
of kernel rows, or of kernel columns, that the faulty cells touch (``rank_bound``).

Whether a line is a row depends on the address map, the order in which the kernel's cells are
laid onto the lines (one 4-bit index per cell, as in ``faults.py``):

* ``"C"``: row-major, the order NumPy stores the kernel in. A line of d_out cells is one kernel
  row. A line of another length can cover parts of two rows.
* ``"F"``: column-major. A line of d_in cells is one kernel column.
* ``"scrambled"``: a random permutation of the cells, like an interleaved layout. Interleaving
  spreads a burst over many ECC words so that each word sees at most one error. It also spreads
  the failure over the whole kernel, and then the noise has full rank again.

So interleaving for ECC and low-rank repair want opposite layouts: one spreads a line's errors
so that a code can correct each of them, the other keeps them in a few rows so that a rank-r
adapter can cancel them all.

``main`` puts about the same number of faulty cells into a clustered 192x192 and 192x384 kernel,
once as independent cells and once as whole lines under each map, and prints how much of the
fault noise the best rank-r adapter removes. The weights are synthetic (normal), so this
measures capacity, not accuracy: whether some rank-r adapter can cancel the noise, not whether
training finds it (``repair.py`` shows that trained LoRA compensates rather than repairs).
"""

import numpy as np

from .faults import apply_pattern, count_faulted, generate_fault_pattern
from .repair import best_adapter, energy

ORDERS = ("C", "F", "scrambled")
MODES = ("adjacent", "stuck")

# pattern: {path: (flat positions int64, faulted levels uint8)}, the format of faults.py


def address_map(shape, order="C", rng=None):
    """Row-major flat position of the cell at each address of a 2-D kernel ``shape``."""
    rows, cols = shape
    if order == "C":
        return np.arange(rows * cols)
    if order == "F":                    # address j * rows + i holds cell (i, j)
        return np.arange(rows * cols).reshape(rows, cols).T.reshape(-1)
    if order == "scrambled":
        return np.random.default_rng(rng).permutation(rows * cols)
    raise ValueError(f"order must be one of {ORDERS}, got {order!r}")


def generate_line_pattern(encoding, n_lines, seed, order="C", line_len=None, mode="adjacent"):
    """Fail ``n_lines`` whole lines in every matrix, in the pattern format of ``faults.py``.

    A kernel of any shape is viewed as (-1, last axis), and its addresses are cut into lines of
    ``line_len`` cells (default: one row for ``"C"`` and ``"scrambled"``, one column for
    ``"F"``). In ``"adjacent"`` mode every cell of a failed line moves one level, as in
    ``faults.py``; in ``"stuck"`` mode every cell of a line reads one random level, and cells
    already at that level are left out of the pattern. Matrices are visited in sorted path
    order, so the same seed always gives the same pattern.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    rng = np.random.default_rng(seed)
    pattern = {}
    for path in sorted(encoding, key=str):
        cb, idx = encoding[path]
        k, flat = len(cb), idx.reshape(-1)
        shape = (flat.size // idx.shape[-1], idx.shape[-1])
        addr = address_map(shape, order, rng)
        length = line_len or (shape[0] if order == "F" else shape[1])
        total = -(-flat.size // length)
        if not 0 <= n_lines <= total:
            raise ValueError(f"{path}: n_lines must be in [0, {total}], got {n_lines}")
        lines = [addr[i * length:(i + 1) * length]
                 for i in np.sort(rng.choice(total, n_lines, replace=False))]
        pos = np.concatenate(lines) if lines else np.zeros(0, dtype=np.int64)
        before = flat[pos].astype(np.int16)
        if mode == "adjacent":
            after = before + rng.integers(0, 2, pos.size, dtype=np.int16) * 2 - 1
            after[before == 0] = 1
            after[before == k - 1] = k - 2
        else:
            after = np.repeat(rng.integers(0, k, n_lines), [len(c) for c in lines])
        keep = after != before
        order_ = np.argsort(pos[keep], kind="stable")
        pattern[path] = (pos[keep][order_].astype(np.int64),
                         after[keep][order_].astype(np.uint8))
    return pattern


def rank_bound(positions, shape):
    """Largest rank that noise confined to ``positions`` of a (rows, cols) matrix can have."""
    positions = np.asarray(positions)
    rows, cols = np.unique(positions // shape[1]), np.unique(positions % shape[1])
    return int(min(rows.size, cols.size))


def removable_share(noise, rank):
    """Share of ``energy(noise)`` that the best rank-r adapter (``repair.best_adapter``) removes."""
    a, b = best_adapter(noise, rank)
    return 1 - energy(noise + a @ b) / energy(noise)


def rank_needed(noise, share=0.9):
    """Smallest rank whose best adapter removes at least ``share`` of the noise energy."""
    s2 = np.linalg.svd(np.asarray(noise, dtype=np.float64), compute_uv=False) ** 2
    return int(np.searchsorted(np.cumsum(s2) / np.sum(s2), share * (1 - 1e-12)) + 1)


def scenarios(n_lines):
    """(label, keyword arguments of ``generate_line_pattern``) for ``main``."""
    return [(f"{n_lines} word lines, row-major", dict(order="C")),
            (f"{n_lines} word lines stuck, row-major", dict(order="C", mode="stuck")),
            (f"{n_lines} 128-cell lines, row-major", dict(order="C", line_len=128)),
            (f"{n_lines} bit lines, column-major", dict(order="F")),
            (f"{n_lines} word lines, scrambled", dict(order="scrambled"))]


def main(n_lines=4, seed=7):
    from .clustering import cluster_tensor

    print(f"Fault noise in a K=16 clustered kernel (normal weights): share the best rank-r "
          f"adapter removes")
    head = (f"  {'faults':<34}{'cells':>7}{'rank':>6}{'bound':>7}{'rank 4':>8}{'rank 16':>9}"
            f"{'rank for 90%':>14}")
    for shape in ((192, 192), (192, 384)):
        cb, idx = cluster_tensor(np.random.default_rng(0).normal(size=shape))
        enc = {"w": (cb, idx)}
        rows = []
        for label, kwargs in scenarios(n_lines):
            rows.append((label, generate_line_pattern(enc, n_lines, seed, **kwargs)))
        cells = count_faulted(rows[0][1])
        rows.insert(0, ("independent cells",
                        generate_fault_pattern(enc, cells / idx.size, seed)))
        print(f"\n{'x'.join(map(str, shape))}\n{head}")
        for label, pattern in rows:
            noise = (cb[apply_pattern(enc, pattern)["w"]] - cb[idx]).astype(np.float64)
            print(f"  {label:<34}{count_faulted(pattern):>7}{np.linalg.matrix_rank(noise):>6}"
                  f"{rank_bound(pattern['w'][0], shape):>7}{removable_share(noise, 4):>8.1%}"
                  f"{removable_share(noise, 16):>9.1%}{rank_needed(noise):>14}")


if __name__ == "__main__":
    main()
