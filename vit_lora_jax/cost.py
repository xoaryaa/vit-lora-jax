"""FLOP and memory-traffic accounting for unmerged LoRA adapters, with a roofline bound.

The README measures that unmerged adapters add far more latency than FLOPs. This module
counts what the adapter branch asks of the hardware, so the gap can be reasoned about:

    python -m vit_lora_jax.cost

Every matmul is an ``Op`` with its FLOPs (2 per multiply-add) and the bytes it must read
and write if its operands and result live in GPU memory. The roofline model bounds the time
of one op from below by

    max(flops / peak_flops, bytes / peak_bandwidth)

An op whose FLOPs per byte fall below the machine balance (peak_flops / peak_bandwidth) is
memory-bound: its time is set by the tensors it touches, not by its arithmetic.

For a Linear applied to ``n`` rows, the adapter branch is three steps:

    down  z = x A      reads n*d_in + A,  writes n*r
    up    u = z B      reads n*r + B,     writes n*d_out
    sum   y = base + u

The sum has two accountings. ``fused=True`` adds u inside the base layer's bias add, so the
only extra traffic is reading u. ``fused=False`` is a separate pass that reads both terms and
writes y. Multiplying by alpha/r is not counted, because it is 1 here (alpha = r = 4).

The same counts answer a second question: would reading the base weights as 4-bit indices
(or INT8) instead of FP32 make the model faster, if a kernel decoded them on the fly? Only the
weight term of a Linear's traffic changes with the format, so the answer depends on how many
rows share each weight read. ``compute_bound_rows`` gives the row count at which a layer stops
being memory-bound for a given format. The decode itself (a 16-entry lookup per weight, or a
scale per channel) is assumed to hide under the matmul, as in fused weight-only kernels.

These are counts and lower bounds, not measurements. They use datasheet peaks, ignore caches,
and only cover matmuls and the adapter sum (no softmax, GELU or LayerNorm).
"""

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

FP32 = 4   # bytes

# Stored weight formats for a Linear kernel: bits per weight, and the FP32 values stored next
# to them. INT8 keeps one scale per output channel (``quant.py``), the clustered format one
# K=16 codebook per matrix (``clustering.py``).
FORMATS = {
    "fp32": (32, lambda d_in, d_out: 0),
    "int8": (8, lambda d_in, d_out: d_out),
    "4bit": (4, lambda d_in, d_out: 16),
}


@dataclass(frozen=True)
class Op:
    name: str
    flops: int
    bytes: int

    @property
    def intensity(self):
        """Arithmetic intensity in FLOPs per byte."""
        return self.flops / self.bytes


@dataclass(frozen=True)
class Machine:
    name: str
    peak_flops: float       # FP32 FLOP/s
    peak_bandwidth: float   # bytes/s

    @property
    def balance(self):
        """FLOPs per byte at which compute and memory take equally long."""
        return self.peak_flops / self.peak_bandwidth

    def seconds(self, ops):
        """Roofline lower bound for running ``ops`` one after another."""
        return sum(max(o.flops / self.peak_flops, o.bytes / self.peak_bandwidth) for o in ops)


T4 = Machine("NVIDIA T4 (datasheet peak)", peak_flops=8.1e12, peak_bandwidth=320e9)


def matmul(name, n, d_in, d_out, batch=1):
    """``batch`` independent products (n, d_in) @ (d_in, d_out)."""
    return Op(name, 2 * batch * n * d_in * d_out,
              FP32 * batch * (n * d_in + d_in * d_out + n * d_out))


def weight_bytes(d_in, d_out, fmt="fp32"):
    """Bytes read to fetch one (d_in, d_out) kernel stored in format ``fmt``."""
    bits, extra = FORMATS[fmt]
    return -(-d_in * d_out * bits // 8) + FP32 * extra(d_in, d_out)


def linear(name, n, d_in, d_out, fmt="fp32"):
    """x @ W for ``n`` FP32 rows, with W read in format ``fmt`` and decoded on the fly."""
    return Op(name, 2 * n * d_in * d_out,
              FP32 * n * (d_in + d_out) + weight_bytes(d_in, d_out, fmt))


def compute_bound_rows(d_in, d_out, fmt="fp32", machine=T4):
    """Fewest rows at which ``linear`` reaches ``machine.balance``, or None if it never does.

    Intensity 2 n d_in d_out / (4 n (d_in + d_out) + W) rises with n toward the ceiling
    d_in d_out / (2 (d_in + d_out)), set by the activations alone. A layer whose ceiling is
    below the machine balance stays memory-bound at any batch, whatever the weight format.
    """
    slope = 2 * d_in * d_out - machine.balance * FP32 * (d_in + d_out)
    if slope <= 0:
        return None
    return math.ceil(machine.balance * weight_bytes(d_in, d_out, fmt) / slope)


def linear_layers(batch, *, patch=4, dim=192, depth=6, mlp_dim=384, num_classes=10, img=32):
    """(name, rows, d_in, d_out) of every Linear in ``model.ViT``, for one forward pass.

    Rows are batch * tokens, except for the head, which runs after average pooling.
    """
    rows = batch * (img // patch) ** 2
    layers = [("embed", rows, patch * patch * 3, dim)]
    for i in range(depth):
        layers += [(f"block{i}.{p}", rows, dim, dim) for p in "qkvo"]
        layers += [(f"block{i}.fc1", rows, dim, mlp_dim), (f"block{i}.fc2", rows, mlp_dim, dim)]
    return layers + [("head", batch, dim, num_classes)]


def base_ops(batch, *, heads=3, fmt="fp32", **config):
    """Every matmul of the plain ViT: the Linear layers and the two attention products.

    ``fmt`` is the stored format of the Linear kernels; the attention products multiply two
    activations, so they stay FP32.
    """
    ops = [linear(*layer, fmt=fmt) for layer in linear_layers(batch, **config)]
    dim, depth = config.get("dim", 192), config.get("depth", 6)
    tokens, d = (config.get("img", 32) // config.get("patch", 4)) ** 2, dim // heads
    for i in range(depth):
        ops.append(matmul(f"block{i}.qk", tokens, d, tokens, batch=batch * heads))
        ops.append(matmul(f"block{i}.att_v", tokens, tokens, d, batch=batch * heads))
    return ops


def adapter_ops(batch, rank=4, *, fused=True, **config):
    """What unmerged rank-``rank`` adapters on every Linear add to ``base_ops``."""
    ops = []
    for name, n, d_in, d_out in linear_layers(batch, **config):
        ops.append(matmul(f"{name}.down", n, d_in, rank))
        ops.append(matmul(f"{name}.up", n, rank, d_out))
        ops.append(Op(f"{name}.sum", n * d_out, FP32 * n * d_out * (1 if fused else 3)))
    return ops


def measured_latency(notebook):
    """{(model, batch): median ms} from the benchmark output saved in the notebook."""
    cells = json.loads(Path(notebook).read_text())["cells"]
    text = "".join("".join(o.get("text", "")) for c in cells for o in c.get("outputs", []))
    # Only the randomized-order benchmark prints a [min-max] range after each median.
    out = {}
    for line in text.splitlines():
        for batch, ms in re.findall(r"b=(\d+): ([\d.]+) ms \[", line):
            out[line.split("  ")[0].strip(), int(batch)] = float(ms)
    return out


def main(notebook=Path(__file__).parents[1] / "vit_lora_jax.ipynb"):
    total = lambda ops, field: sum(getattr(o, field) for o in ops)
    measured = measured_latency(notebook)
    print(f"{T4.name}: {T4.peak_flops / 1e12:.1f} TFLOP/s, {T4.peak_bandwidth / 1e9:.0f} GB/s, "
          f"balance {T4.balance:.1f} FLOP/byte\n")

    print("One 192x192 Linear at batch 256")
    n = 256 * 64
    for op in (matmul("base x W", n, 192, 192), matmul("down x A", n, 192, 4),
               matmul("up z B", n, 4, 192)):
        bound = "memory" if op.intensity < T4.balance else "compute"
        print(f"  {op.name:<9} {op.flops / 1e6:7.1f} MFLOP {op.bytes / 1e6:5.1f} MB "
              f"{op.intensity:5.1f} FLOP/byte  {bound}-bound")

    for batch in (1, 256):
        base = base_ops(batch)
        print(f"\nWhole model, batch {batch}: what rank-4 adapters add")
        gap = measured["LoRA unmerged", batch] - measured["base FP32", batch]
        for fused in (True, False):
            extra = adapter_ops(batch, fused=fused)
            ms = 1e3 * T4.seconds(extra)
            print(f"  sum {'fused   ' if fused else 'separate'}  "
                  f"FLOPs +{total(extra, 'flops') / total(base, 'flops'):.1%}  "
                  f"bytes +{total(extra, 'bytes') / total(base, 'bytes'):.0%} "
                  f"({total(extra, 'bytes') / 1e6:.1f} MB)  bound {ms:.3f} ms "
                  f"= {ms / gap:.0%} of the measured {gap:.2f} ms gap")
        floor = 1e3 * T4.seconds(base)
        print(f"  base model: bound {floor:.3f} ms, measured {measured['base FP32', batch]:.2f} ms "
              f"({measured['base FP32', batch] / floor:.1f}x the bound)")

    print("\nAdapter rank at batch 256 (sum fused)")
    base = base_ops(256)
    for rank in (1, 4, 16, 64):
        extra = adapter_ops(256, rank)
        print(f"  r={rank:<3} FLOPs +{total(extra, 'flops') / total(base, 'flops'):.1%}  "
              f"traffic {total(extra, 'bytes') / 1e9:.2f} GB  "
              f"bound {1e3 * T4.seconds(extra):.2f} ms")


    print("\nWeight format of the base kernels (decoded on the fly, adapters FP32)")
    print("  rows needed to be compute-bound, per Linear shape (64 rows = 1 image):")
    for label, d_in, d_out in (("embed 48x192", 48, 192), ("q/k/v/o 192x192", 192, 192),
                               ("fc1 192x384", 192, 384), ("head 192x10", 192, 10),
                               ("LLM 4096x4096", 4096, 4096)):
        rows = [compute_bound_rows(d_in, d_out, f) for f in FORMATS]
        print(f"    {label:<16} " + "  ".join(
            f"{f} {'never' if r is None else r:>5}" for f, r in zip(FORMATS, rows)))
    for batch in (1, 256):
        print(f"  whole model, batch {batch}:")
        ref = T4.seconds(base_ops(batch))
        for fmt in FORMATS:
            ops = base_ops(batch, fmt=fmt)
            w = sum(weight_bytes(d_in, d_out, fmt) for _, _, d_in, d_out in linear_layers(batch))
            for lora in (False, True):
                full = ops + (adapter_ops(batch) if lora else [])
                b = total(full, "bytes")
                print(f"    {fmt + (' + LoRA' if lora else ''):<12} bytes {b / 1e6:8.2f} MB  "
                      f"base weights {w / b:5.1%}  bound {1e3 * T4.seconds(full):7.3f} ms  "
                      f"({T4.seconds(full) / ref:.2f}x FP32)")
    for fmt in FORMATS:
        op = linear("llm", 1, 4096, 4096, fmt)
        print(f"  LLM decode step, one 4096x4096 Linear on 1 row, {fmt}: "
              f"{1e6 * T4.seconds([op]):.1f} us, {op.intensity:.2f} FLOP/byte")


if __name__ == "__main__":
    main()
