import numpy as np
import pytest

from vit_lora_jax.quant import (QMAX, dequantize, fake_quantize, quantize_kernel,
                                quantize_params, storage_breakdown)


def kernel(d_in=48, d_out=32, seed=0):
    return np.random.default_rng(seed).normal(scale=0.05, size=(d_in, d_out)).astype(np.float32)


def notebook_quantize_int8(w, per_channel=True):
    """The notebook's cell 22 rule for one kernel, kept verbatim as a reference."""
    s = np.abs(w).max(axis=0, keepdims=True) if per_channel else np.abs(w).max()
    s = np.where(s == 0, 1.0, s) / 127.0
    return (np.clip(np.round(w / s), -127, 127) * s).astype(np.float32)


@pytest.mark.parametrize("per_channel", [True, False])
def test_matches_notebook(per_channel):
    w = kernel()
    np.testing.assert_array_equal(fake_quantize(w, per_channel),
                                  notebook_quantize_int8(w, per_channel))


@pytest.mark.parametrize("per_channel", [True, False])
def test_codes_symmetric_range_and_shapes(per_channel):
    w = kernel()
    codes, s = quantize_kernel(w, per_channel)
    assert codes.dtype == np.int8 and codes.shape == w.shape
    assert s.dtype == np.float32
    assert s.shape == ((1, w.shape[1]) if per_channel else ())
    assert codes.min() >= -QMAX and codes.max() <= QMAX       # -128 is never used
    # the largest-magnitude weight of each channel (or the tensor) lands on +-127
    axis = 0 if per_channel else None
    assert np.all(np.abs(codes).max(axis=axis) == QMAX)


@pytest.mark.parametrize("per_channel", [True, False])
def test_error_at_most_half_a_step(per_channel):
    w = kernel(seed=1)
    codes, s = quantize_kernel(w, per_channel)
    err = np.abs(w - dequantize(codes, s))
    assert np.all(err <= np.broadcast_to(s, w.shape) / 2 * (1 + 1e-5))


@pytest.mark.parametrize("per_channel", [True, False])
def test_odd_symmetry(per_channel):
    w = kernel(seed=2)
    np.testing.assert_array_equal(quantize_kernel(-w, per_channel)[0],
                                  -quantize_kernel(w, per_channel)[0])


@pytest.mark.parametrize("per_channel", [True, False])
def test_idempotent(per_channel):
    """Weights already on the INT8 grid keep the same codes when quantized again."""
    w1 = fake_quantize(kernel(seed=3), per_channel)
    c1, s1 = quantize_kernel(w1, per_channel)
    c2, _ = quantize_kernel(fake_quantize(w1, per_channel), per_channel)
    np.testing.assert_array_equal(c1, c2)
    np.testing.assert_allclose(fake_quantize(w1, per_channel), w1, rtol=1e-6, atol=0)


def test_zero_column_has_no_nan():
    w = kernel()
    w[:, 3] = 0.0
    codes, s = quantize_kernel(w, per_channel=True)
    assert np.all(np.isfinite(s)) and s[0, 3] == np.float32(1 / 127)
    assert np.all(codes[:, 3] == 0)
    assert np.all(fake_quantize(np.zeros((4, 4), np.float32), False) == 0)


def test_per_channel_protects_small_channels_from_an_outlier():
    """One large output channel sets the per-tensor step; small channels then round to 0."""
    w = kernel(seed=4)
    w[:, 0] *= 1000.0                                  # outlier channel
    per_tensor, per_channel = fake_quantize(w, False), fake_quantize(w, True)
    small = w[:, 1:]
    assert np.all(per_tensor[:, 1:] == 0)               # all information in them is lost
    rel = np.linalg.norm(per_channel[:, 1:] - small) / np.linalg.norm(small)
    assert rel < 0.01
    # per channel is never worse than per tensor: every column's step is no larger
    assert np.all(quantize_kernel(w, True)[1] <= quantize_kernel(w, False)[1])


def test_quantize_params_touches_only_kernels():
    rng = np.random.default_rng(5)
    params = {"embed": {"kernel": kernel(12, 8), "bias": rng.normal(size=8).astype(np.float32)},
              "pos": rng.normal(size=(1, 4, 8)).astype(np.float32),
              "blocks": {0: {"ln1": {"scale": np.ones(8, np.float32)},
                             "fc1": {"kernel": kernel(8, 16, seed=6),
                                     "bias": np.zeros(16, np.float32)}}}}
    before = {"k": params["embed"]["kernel"].copy(), "pos": params["pos"].copy()}
    out = quantize_params(params)
    np.testing.assert_array_equal(params["embed"]["kernel"], before["k"])     # input untouched
    np.testing.assert_array_equal(out["pos"], before["pos"])
    np.testing.assert_array_equal(out["embed"]["bias"], params["embed"]["bias"])
    np.testing.assert_array_equal(out["blocks"][0]["ln1"]["scale"], 1.0)
    np.testing.assert_array_equal(out["embed"]["kernel"], fake_quantize(before["k"]))
    np.testing.assert_array_equal(out["blocks"][0]["fc1"]["kernel"],
                                  fake_quantize(params["blocks"][0]["fc1"]["kernel"]))


def test_storage_toy_dict():
    params = {"a": {"kernel": np.zeros((4, 6)), "bias": np.zeros(6)},
              "b": {"kernel": np.zeros((6, 3)), "bias": np.zeros(3)}}
    # 42 kernel weights, 9 other parameters
    assert storage_breakdown(params, "fp32")["total"] == 4 * 51
    assert storage_breakdown(params, "int8_per_channel") == {
        "fp32_other": 36, "kernels": 42, "scales": 4 * 9, "total": 114}
    assert storage_breakdown(params, "int8_per_tensor")["scales"] == 8
    cl = storage_breakdown(params, "clustered", k=16, adapter_params=10)
    assert cl == {"fp32_other": 36, "kernels": 21, "codebooks": 128, "adapters": 40,
                  "total": 225}
    assert storage_breakdown(params, "clustered", k=5)["kernels"] == 9 + 7   # 3 bits: 72/8, ceil(54/8)
    with pytest.raises(ValueError):
        storage_breakdown(params, "int4")
    with pytest.raises(ValueError):
        storage_breakdown(params, "fp32", adapter_params=10)


def test_storage_matches_readme_deployment_table():
    """The logical sizes in the README come from the default ViT's shapes."""
    pytest.importorskip("flax")
    from flax import nnx

    from vit_lora_jax.lora import adapter_count, attach_lora
    from vit_lora_jax.model import ViT

    vit = ViT(rngs=nnx.Rngs(0))
    params = nnx.to_pure_dict(nnx.state(vit, nnx.Param))
    n_adapter = adapter_count(attach_lora(vit))
    assert n_adapter == 66_280

    fp32 = storage_breakdown(params, "fp32")
    clustered = storage_breakdown(params, "clustered", k=16, adapter_params=n_adapter)
    int8_ch = storage_breakdown(params, "int8_per_channel")
    int8_t = storage_breakdown(params, "int8_per_tensor")

    assert fp32["total"] == 4 * 1_806_154 == 7_224_616
    assert clustered == {"fp32_other": 102_184, "kernels": 890_304, "codebooks": 2_432,
                         "adapters": 265_120, "total": 1_260_040}
    assert int8_ch == {"fp32_other": 102_184, "kernels": 1_780_608, "scales": 33_064,
                       "total": 1_915_856}
    assert int8_t["total"] == 1_882_944
    # as printed in the README (decimal MB)
    assert [round(x["total"] / 1e6, 2) for x in (fp32, clustered, int8_ch)] == [7.22, 1.26, 1.92]
