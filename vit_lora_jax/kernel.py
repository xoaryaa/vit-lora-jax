"""A Pallas kernel that multiplies by 4-bit clustered weights without decoding them in memory.

``cost.py`` predicts that reading the base kernels as 4-bit codebook indices instead of FP32
only pays when a kernel decodes them on the fly, and it assumes the decode (a 16-entry lookup
per weight) hides under the matmul. This module is that kernel, so the assumption can be read,
tested and, on a GPU, timed:

    y = x @ codebook[indices]  (+ z @ B, the LoRA up-projection, if given)

where ``indices`` stay packed two per byte the whole way to the kernel. The decoded FP32 weights
only ever exist one tile at a time, on chip.

Packing. Row ``i`` of a (K, N) index matrix is paired with row ``i + K/2``, so byte ``i`` holds
row ``i`` in its low nibble and row ``i + K/2`` in its high nibble. Unpacking a tile then gives
two ordinary (bk, bn) index tiles, one for each half of x's columns, and the product splits as

    x @ W = x[:, :K/2] @ W[:K/2] + x[:, K/2:] @ W[K/2:]

so the kernel never has to interleave rows, which Triton does not do cheaply. The two halves of
x are passed as the same array twice, with two block specs, so no copy of x is made.

Decoding. The lookup is a chain of 15 selects against the codebook values, held as scalars.
That lowers everywhere (a gather from a register tile does not in Triton). Each decoded weight
is reused by all ``block_m`` rows of the tile, so the decode costs 15 / ``block_m`` selects per
multiply-add (``decode_share``): 23% at ``block_m = 64``. In FP32 on a T4 both run on the same
CUDA cores, so the decode is only partly hidden, and a taller tile hides more of it. Faulty weights need nothing special: faults change the stored indices,
and the kernel decodes whatever is stored.

LoRA. An unmerged adapter adds (x A) B. The small down-projection z = x A is computed outside;
the up-projection runs in the kernel's epilogue, on the output tile that is already on chip.
That is the ``fused=True`` accounting in ``cost.adapter_ops``: the adapter sum costs no extra
pass over the output. Triton's dot needs every dimension to be at least 16, so the rank is
zero-padded to 16, which changes nothing in the result.

Grid and loops. As in Pallas's GPU matmul, the grid runs over (row block, column block) only,
and each program loops over the K dimension itself, because Pallas on GPU runs all grid steps
in parallel and cannot accumulate into an output block across them. Block sizes must be
powers of two for Triton; an output or row dimension smaller than its block is padded and
masked by Pallas.

Tested on CPU in two ways: ``interpret=True`` runs the kernel body in NumPy-like semantics and
is checked against the plain decode-then-matmul, and ``lower_for_t4`` lowers the real Triton
kernel for a Tesla T4 without a GPU, which checks that every operation in it has a Triton
lowering. Neither says how fast it is; that needs a Colab run (see ROADMAP.md).

    python -m vit_lora_jax.kernel
"""

import math
import warnings

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl

LEVELS = 16          # 4-bit indices
MIN_DOT = 16         # Triton's smallest dot dimension


def pack(indices):
    """Pack a (K, N) index matrix with values below 16 into (K/2, N) bytes.

    Byte ``i`` holds row ``i`` in its low nibble and row ``i + K/2`` in its high nibble.
    """
    idx = np.asarray(indices)
    if idx.ndim != 2 or idx.shape[0] % 2:
        raise ValueError(f"need a 2-D index matrix with an even number of rows, got {idx.shape}")
    if idx.size and (idx.min() < 0 or idx.max() >= LEVELS):
        raise ValueError("indices must be in [0, 16) to fit in 4 bits")
    idx = idx.astype(np.uint8)
    half = idx.shape[0] // 2
    return idx[:half] | (idx[half:] << 4)


def unpack(packed):
    """Inverse of ``pack``."""
    p = np.asarray(packed, dtype=np.uint8)
    return np.concatenate([p & 0xF, p >> 4], axis=0)


def pad_codebook(codebook):
    """A codebook with fewer than 16 levels, padded to 16 with its last value (never selected)."""
    cb = jnp.asarray(codebook, jnp.float32).reshape(-1)
    if not 1 <= cb.size <= LEVELS:
        raise ValueError(f"a 4-bit codebook has 1 to 16 levels, got {cb.size}")
    return jnp.concatenate([cb, jnp.full(LEVELS - cb.size, cb[-1], jnp.float32)])


def _decode(idx, levels):
    """codebook[idx] as a chain of selects; ``levels`` are 16 scalars."""
    w = jnp.full(idx.shape, levels[0], jnp.float32)
    for level in range(1, LEVELS):
        w = jnp.where(idx == level, levels[level], w)
    return w


def _dot(a, b):
    return jnp.dot(a, b, precision=jax.lax.Precision.HIGHEST,
                   preferred_element_type=jnp.float32)


def _kernel(x_lo_ref, x_hi_ref, w_ref, cb_ref, *rest, block_k, lora):
    if lora:
        z_ref, b_ref, o_ref = rest
    else:
        (o_ref,) = rest
    levels = [cb_ref[level] for level in range(LEVELS)]
    acc = jnp.zeros(o_ref.shape, jnp.float32)
    for k in range(0, w_ref.shape[0], block_k):         # unrolled: K is static and small
        packed = w_ref[k:k + block_k, :]
        lo = _decode(packed & 0xF, levels)
        hi = _decode(packed >> 4, levels)
        acc += _dot(x_lo_ref[:, k:k + block_k], lo) + _dot(x_hi_ref[:, k:k + block_k], hi)
    if lora:
        acc += _dot(z_ref[...], b_ref[...])
    o_ref[...] = acc.astype(o_ref.dtype)


def _pow2_at_least(n, floor=MIN_DOT):
    return max(floor, 1 << max(0, math.ceil(math.log2(max(n, 1)))))


def _block_k(half):
    """Largest power-of-two chunk of the K/2 packed rows, at most 32 and at least 16."""
    for b in (32, 16):
        if half % b == 0:
            return b
    raise ValueError(f"K/2 = {half} must be a multiple of {MIN_DOT} for Triton's dot; "
                     f"pad the layer's inputs with pad_k (K = {2 * half})")


def pad_k(x, indices, multiple=2 * MIN_DOT):
    """Zero-pad x's columns and the index rows so K is a multiple of ``multiple``.

    The padded columns of x are zero, so whatever the padded indices decode to adds nothing.
    The patch embedding (K = 48) needs this: it becomes K = 64, a third more FLOPs for that
    layer. The pad can be folded into the patchify reshape that builds x anyway.
    """
    k = np.shape(indices)[0]
    extra = -k % multiple
    x = jnp.pad(jnp.asarray(x, jnp.float32), ((0, 0), (0, extra)))
    return x, np.pad(np.asarray(indices), ((0, extra), (0, 0)))


def decode_matmul(x, packed, codebook, lora=None, *, block_m=64, block_n=64, interpret=False):
    """``x @ codebook[unpack(packed)]``, plus ``z @ B`` if ``lora=(z, B)`` is given.

    ``x`` is (M, K) FP32, ``packed`` (K/2, N) uint8 from ``pack``, ``codebook`` at most 16
    values. ``z`` is the down-projection x A, shape (M, r), and ``B`` is (r, N).
    """
    x = jnp.asarray(x, jnp.float32)
    m, k = x.shape
    half, n = packed.shape
    if k != 2 * half:
        raise ValueError(f"x has {k} columns but packed weights have {2 * half} rows")
    bk = _block_k(half)
    bm = min(block_m, _pow2_at_least(m))
    bn = min(block_n, _pow2_at_least(n))

    operands = [x, x, jnp.asarray(packed, jnp.uint8), pad_codebook(codebook)]
    in_specs = [
        pl.BlockSpec((bm, half), lambda i, j: (i, 0)),   # x[:, :K/2]
        pl.BlockSpec((bm, half), lambda i, j: (i, 1)),   # x[:, K/2:], block 1 of width K/2
        pl.BlockSpec((half, bn), lambda i, j: (0, j)),
        pl.BlockSpec((LEVELS,), lambda i, j: (0,)),
    ]
    if lora is not None:
        z, b = (jnp.asarray(a, jnp.float32) for a in lora)
        r = z.shape[1]
        if z.shape[0] != m or b.shape != (r, n):
            raise ValueError(f"lora z must be ({m}, r) and B (r, {n}), got {z.shape}, {b.shape}")
        rp = _pow2_at_least(r)
        z = jnp.pad(z, ((0, 0), (0, rp - r)))
        b = jnp.pad(b, ((0, rp - r), (0, 0)))
        operands += [z, b]
        in_specs += [pl.BlockSpec((bm, rp), lambda i, j: (i, 0)),
                     pl.BlockSpec((rp, bn), lambda i, j: (0, j))]

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*Pallas Triton backend is deprecated.*")
        return pl.pallas_call(
            lambda *refs: _kernel(*refs, block_k=bk, lora=lora is not None),
            out_shape=jax.ShapeDtypeStruct((m, n), jnp.float32),
            grid=(pl.cdiv(m, bm), pl.cdiv(n, bn)),
            in_specs=in_specs,
            out_specs=pl.BlockSpec((bm, bn), lambda i, j: (i, j)),
            interpret=interpret,
        )(*operands)


def reference(x, indices, codebook, lora=None):
    """The same product the slow way: decode every weight in memory, then multiply."""
    y = jnp.dot(jnp.asarray(x, jnp.float32), jnp.asarray(codebook, jnp.float32)[indices],
                precision=jax.lax.Precision.HIGHEST)
    if lora is not None:
        z, b = lora
        y = y + jnp.dot(z, b, precision=jax.lax.Precision.HIGHEST)
    return y


def lower_for_t4(m, k, n, rank=None, **blocks):
    """Lower the Triton kernel for a Tesla T4 on a machine without one; returns the StableHLO text.

    This runs Pallas's Triton lowering for compute capability 7.5, so an operation that Triton
    cannot express fails here. It does not compile to PTX or run anything.
    """
    from jax.sharding import AbstractDevice, AbstractMesh, AxisType, use_abstract_mesh

    device = AbstractDevice(device_kind="Tesla T4", num_cores=None, platform="cuda")
    mesh = AbstractMesh((1,), ("x",), (AxisType.Explicit,), abstract_device=device)
    x = jax.ShapeDtypeStruct((m, k), jnp.float32)
    w = jax.ShapeDtypeStruct((k // 2, n), jnp.uint8)
    cb = jax.ShapeDtypeStruct((LEVELS,), jnp.float32)
    args = [x, w, cb]
    if rank is not None:
        args.append((jax.ShapeDtypeStruct((m, rank), jnp.float32),
                     jax.ShapeDtypeStruct((rank, n), jnp.float32)))
    fn = jax.jit(lambda *a: decode_matmul(*a, **blocks))
    with warnings.catch_warnings(), use_abstract_mesh(mesh):
        warnings.filterwarnings("ignore", message=".*Pallas Triton backend is deprecated.*")
        return fn.trace(*args).lower(lowering_platforms=("cuda",)).as_text()


def decode_share(block_m=64):
    """Selects per multiply-add: 15 per decoded weight, shared by the ``block_m`` rows of a tile."""
    return (LEVELS - 1) / block_m


def tile_bytes(m, k, n, *, block_m=64, block_n=64, bits=4, rank=None):
    """Bytes the kernel reads from and writes to GPU memory, with no cache reuse across programs.

    Each of the ceil(m / block_m) row blocks reads every weight once, and each of the
    ceil(n / block_n) column blocks reads its rows of x once. ``cost.linear`` counts every
    operand once, which is the limit of perfect reuse; the ratio of the two is how much the
    tiling, not the weight format, sets the traffic.
    """
    bm = min(block_m, _pow2_at_least(m))
    bn = min(block_n, _pow2_at_least(n))
    row_blocks, col_blocks = -(-m // bm), -(-n // bn)
    weights = row_blocks * (k * n * bits // 8 + 4 * LEVELS)
    acts = col_blocks * 4 * m * k + 4 * m * n
    if rank is not None:
        acts += col_blocks * 4 * m * rank + row_blocks * 4 * rank * n
    return weights + acts


def main():
    from . import cost

    rng = np.random.default_rng(0)
    print("Fused 4-bit decode + matmul, Pallas interpret mode on CPU vs. decode-then-matmul")
    for name, m, k, n in (("embed", 64, 48, 192), ("q/k/v/o", 256, 192, 192),
                          ("fc1", 256, 192, 384), ("fc2", 256, 384, 192), ("head", 4, 192, 10)):
        x = rng.standard_normal((m, k), np.float32)
        idx = rng.integers(0, LEVELS, (k, n))
        note = ""
        if (k // 2) % MIN_DOT:
            xp, idxp = pad_k(x, idx)
            note = f", K padded {k} -> {xp.shape[1]}"
        else:
            xp, idxp = x, idx
        cb = np.sort(rng.standard_normal(LEVELS)).astype(np.float32) * 0.05
        lora = (rng.standard_normal((m, 4), np.float32), rng.standard_normal((4, n), np.float32))
        got = decode_matmul(xp, pack(idxp), cb, lora, interpret=True)
        err = float(jnp.max(jnp.abs(got - reference(x, idx, cb, lora))))
        lower_for_t4(m, xp.shape[1], n, rank=4)
        print(f"  {name:<8} ({m}x{k}) @ ({k}x{n}): max |error| {err:.1e}, lowers for T4{note}")

    print("\nDecode selects per multiply-add: " + ", ".join(
        f"block_m={b}: {decode_share(b):.0%}" for b in (16, 64, 128)))

    print("\nGPU memory traffic of one layer, MB: every operand read once (cost.linear) vs. this")
    print("kernel's tiling with no cache reuse across programs (tile_bytes)")
    print("  batch  layer             FP32 once  4-bit once  4-bit tiled 64x64  4-bit tiled 128x128")
    for batch in (1, 256):
        rows = batch * 64
        for name, k, n in (("q/k/v/o 192x192", 192, 192), ("fc1 192x384", 192, 384),
                           ("fc2 384x192", 384, 192)):
            once = [cost.linear("", rows, k, n, f).bytes for f in ("fp32", "4bit")]
            tiled = [tile_bytes(rows, k, n, block_m=b, block_n=b) for b in (64, 128)]
            print(f"  {batch:>5}  {name:<16} {once[0] / 1e6:10.3f} {once[1] / 1e6:11.3f} "
                  f"{tiled[0] / 1e6:18.3f} {tiled[1] / 1e6:20.3f}")

if __name__ == "__main__":
    main()
