import math
from pathlib import Path

import pytest

from vit_lora_jax.cost import (FORMATS, T4, Machine, Op, adapter_ops, base_ops,
                               compute_bound_rows, linear, linear_layers, matmul,
                               measured_latency, weight_bytes)

NOTEBOOK = Path(__file__).parents[1] / "vit_lora_jax.ipynb"
CONFIGS = [{}, dict(patch=8, dim=24, depth=2, heads=2, mlp_dim=40, num_classes=5)]


def traced_matmuls(model, batch):
    """Sorted (FLOPs, bytes) of every dot_general in the jaxpr of the real forward pass."""
    import jax
    found = []
    # A new lambda per call: JAX caches traces by callable, so tracing the same model object
    # again after attach_lora (which edits it in place) would return the old trace.
    for eqn in jax.make_jaxpr(lambda x: model(x))(jax.numpy.zeros((batch, 32, 32, 3))).jaxpr.eqns:
        if eqn.primitive.name == "dot_general":
            lhs, rhs = (v.aval for v in eqn.invars)
            out = eqn.outvars[0].aval
            contracted = eqn.params["dimension_numbers"][0][0]
            flops = 2 * out.size * math.prod(lhs.shape[d] for d in contracted)
            found.append((flops, 4 * (lhs.size + rhs.size + out.size)))
    return sorted(found)


@pytest.mark.parametrize("config", CONFIGS, ids=["default", "tiny"])
@pytest.mark.parametrize("batch", [1, 3])
def test_counts_match_the_traced_model(config, batch):
    """The hand-written op list is what JAX actually traces, with and without adapters."""
    pytest.importorskip("flax")
    from flax import nnx

    from vit_lora_jax.lora import attach_lora
    from vit_lora_jax.model import ViT

    counted = lambda ops: sorted((o.flops, o.bytes) for o in ops)
    model = ViT(rngs=nnx.Rngs(0), **config)
    base = base_ops(batch, **config)
    assert traced_matmuls(model, batch) == counted(base)

    linear_config = {k: v for k, v in config.items() if k != "heads"}
    adapters = [o for o in adapter_ops(batch, rank=3, **linear_config)
                if not o.name.endswith(".sum")]
    assert traced_matmuls(attach_lora(model, rank=3), batch) == counted(base + adapters)


def test_layer_shapes_give_the_readme_parameter_counts():
    layers = linear_layers(1)
    assert len(layers) == 38
    assert sum(m * n for _, _, m, n in layers) == 1_780_608
    assert sum(4 * (m + n) for _, _, m, n in layers) == 66_280


def test_adapters_are_memory_bound_where_the_base_layer_is_not():
    n = 256 * 64
    assert matmul("base", n, 192, 192).intensity > T4.balance
    for op in adapter_ops(256):
        if not op.name.startswith("head"):      # the head runs on pooled rows, all tiny
            assert op.intensity < T4.balance / 10, op.name


def test_rank_scales_flops_but_barely_moves_traffic():
    total = lambda rank, field: sum(
        getattr(o, field) for o in adapter_ops(256, rank) if not o.name.endswith(".sum"))
    assert total(16, "flops") == 4 * total(4, "flops")
    assert total(16, "bytes") < 1.06 * total(4, "bytes")


def test_separate_sum_adds_one_read_and_one_write_per_layer():
    fused = sum(o.bytes for o in adapter_ops(2))
    separate = sum(o.bytes for o in adapter_ops(2, fused=False))
    assert separate - fused == sum(2 * 4 * n * d_out for _, n, _, d_out in linear_layers(2))


def test_roofline_takes_the_slower_side_of_each_op():
    m = Machine("toy", peak_flops=100, peak_bandwidth=10)
    compute, memory = Op("c", flops=200, bytes=10), Op("m", flops=10, bytes=30)
    assert m.balance == 10
    assert m.seconds([compute]) == 2 and m.seconds([memory]) == 3
    assert m.seconds([compute, memory]) == 5    # per op, not max of the totals (4)


def test_reads_the_randomized_benchmark_from_the_notebook():
    """The notebook also holds an earlier, non-randomized benchmark that must be ignored."""
    got = measured_latency(NOTEBOOK)
    assert len(got) == 6
    assert got["base FP32", 256] == 35.753 and got["LoRA unmerged", 1] == 1.714


SHAPES = [(48, 192), (192, 192), (192, 384), (384, 192), (192, 10), (4096, 4096)]


@pytest.mark.parametrize("d_in, d_out", SHAPES)
def test_fp32_linear_is_the_plain_matmul(d_in, d_out):
    for n in (1, 64, 16384):
        assert linear("x", n, d_in, d_out) == matmul("x", n, d_in, d_out)
    assert base_ops(3, fmt="fp32") == base_ops(3)


@pytest.mark.parametrize("fmt", list(FORMATS))
@pytest.mark.parametrize("d_in, d_out", SHAPES)
def test_compute_bound_rows_is_the_exact_threshold(d_in, d_out, fmt):
    rows = compute_bound_rows(d_in, d_out, fmt)
    intensity = lambda n: linear("x", n, d_in, d_out, fmt).intensity
    if rows is None:
        # The ceiling d_in d_out / (2 (d_in + d_out)) is below the balance: no batch helps.
        assert d_in * d_out / (2 * (d_in + d_out)) <= T4.balance
        assert intensity(10**9) < T4.balance
    else:
        assert intensity(rows) >= T4.balance > intensity(rows - 1)


def test_fewer_bits_need_fewer_rows_and_large_layers_approach_the_weight_only_limit():
    """For huge layers the activation traffic vanishes, so n* -> balance * bytes_per_weight / 2."""
    for d_in, d_out in SHAPES:
        rows = [compute_bound_rows(d_in, d_out, f) for f in ("fp32", "int8", "4bit")]
        if rows[0] is not None:
            assert rows[0] > rows[1] > rows[2]
    d = 2**16
    for fmt, bits in (("fp32", 32), ("int8", 8), ("4bit", 4)):
        assert compute_bound_rows(d, d, fmt) == math.ceil(T4.balance * bits / 16)


def test_one_image_already_saturates_compute_for_compressed_weights():
    """64 tokens per image: past the threshold for INT8 and 4-bit kernels, not for FP32."""
    tokens = 64
    for d_in, d_out in ((192, 192), (192, 384), (384, 192)):
        assert compute_bound_rows(d_in, d_out, "fp32") > tokens
        assert compute_bound_rows(d_in, d_out, "int8") <= tokens
        assert compute_bound_rows(d_in, d_out, "4bit") <= tokens
    assert compute_bound_rows(48, 192) is None and compute_bound_rows(192, 10) is None


def test_weight_format_moves_the_roofline_only_at_small_batch():
    bound = lambda batch, fmt: T4.seconds(base_ops(batch, fmt=fmt))
    assert bound(256, "4bit") > 0.999 * bound(256, "fp32")
    assert bound(1, "int8") < 0.85 * bound(1, "fp32")
    # Once the kernels are INT8 the big layers are compute-bound, so 4-bit adds almost nothing.
    assert bound(1, "4bit") > 0.995 * bound(1, "int8")


def test_weight_bytes_match_the_storage_accounting():
    """The bytes a kernel reads are the bytes quant.storage_breakdown says it stores."""
    pytest.importorskip("flax")
    from flax import nnx

    from vit_lora_jax.model import ViT
    from vit_lora_jax.quant import storage_breakdown

    params = nnx.to_pure_dict(nnx.state(ViT(rngs=nnx.Rngs(0)), nnx.Param))
    read = lambda fmt: sum(weight_bytes(d_in, d_out, fmt) for _, _, d_in, d_out in linear_layers(1))
    stored = lambda fmt, *parts: sum(storage_breakdown(params, fmt)[p] for p in parts)
    assert read("fp32") == stored("fp32", "kernels")
    assert read("int8") == stored("int8_per_channel", "kernels", "scales")
    assert read("4bit") == stored("clustered", "kernels", "codebooks")
