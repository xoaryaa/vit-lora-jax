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

These are counts and lower bounds, not measurements. They use datasheet peaks, ignore caches,
and only cover matmuls and the adapter sum (no softmax, GELU or LayerNorm).
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

FP32 = 4   # bytes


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


def base_ops(batch, *, heads=3, **config):
    """Every matmul of the plain ViT: the Linear layers and the two attention products."""
    ops = [matmul(*layer) for layer in linear_layers(batch, **config)]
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


if __name__ == "__main__":
    main()
