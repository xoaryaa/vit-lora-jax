import numpy as np
import pytest

from vit_lora_jax.clustering import (cluster_tensor, decode, encode_params, get,
                                     kernel_paths)
from vit_lora_jax.faults import apply_pattern, generate_fault_pattern


def make_params(seed=0):
    """A small param tree shaped like nnx.to_pure_dict output for a 1-block ViT."""
    rng = np.random.default_rng(seed)
    w = lambda *s: rng.normal(scale=0.05, size=s).astype(np.float32)
    return {
        "embed": {"kernel": w(48, 32), "bias": w(32)},
        "pos": w(1, 64, 32),
        "blocks": {0: {
            "ln1": {"scale": np.ones(32, np.float32), "bias": np.zeros(32, np.float32)},
            "attn": {n: {"kernel": w(32, 32), "bias": w(32)} for n in "qkvo"},
            "fc1": {"kernel": w(32, 64), "bias": w(64)},
            "fc2": {"kernel": w(64, 32), "bias": w(32)},
        }},
        "head": {"kernel": w(32, 10), "bias": w(10)},
    }


def test_kernel_paths_finds_only_kernels():
    paths = set(kernel_paths(make_params()))
    assert len(paths) == 8                       # embed, q, k, v, o, fc1, fc2, head
    assert ("blocks", 0, "attn", "q", "kernel") in paths
    assert all(p[-1] == "kernel" for p in paths)


def test_codebook_sorted_and_indices_valid():
    w = np.random.default_rng(1).normal(size=(64, 48)).astype(np.float32)
    cb, idx = cluster_tensor(w, k=16)
    assert cb.shape == (16,) and cb.dtype == np.float32
    assert np.all(np.diff(cb) > 0)
    assert idx.shape == w.shape and idx.dtype == np.uint8
    assert idx.max() <= 15


def test_each_weight_maps_to_nearest_centroid():
    w = np.random.default_rng(2).normal(size=(40, 40)).astype(np.float32)
    cb, idx = cluster_tensor(w, k=8)
    nearest = np.abs(w[..., None] - cb).argmin(-1)
    assert np.mean(nearest == idx) > 0.99        # K-means labels are nearest-centroid at convergence


def test_exact_when_tensor_has_k_distinct_values():
    vals = np.linspace(-1, 1, 4, dtype=np.float32)
    w = np.random.default_rng(3).choice(vals, size=(20, 20))
    cb, idx = cluster_tensor(w, k=4)
    np.testing.assert_allclose(cb, vals, atol=1e-6)
    np.testing.assert_allclose(cb[idx], w, atol=1e-6)


def test_encode_is_reproducible():
    params = make_params()
    a, b = encode_params(params), encode_params(params)
    assert a.keys() == b.keys()
    for p in a:
        np.testing.assert_array_equal(a[p][0], b[p][0])
        np.testing.assert_array_equal(a[p][1], b[p][1])


def test_decode_replaces_only_kernels_and_copies():
    params = make_params()
    snapshot = {p: get(params, p).copy() for p in kernel_paths(params)}
    enc = encode_params(params)
    out = decode(params, enc)
    for p, (cb, idx) in enc.items():
        np.testing.assert_array_equal(get(out, p), cb[idx])
        np.testing.assert_array_equal(get(params, p), snapshot[p])     # input untouched
    np.testing.assert_array_equal(out["pos"], params["pos"])
    np.testing.assert_array_equal(out["head"]["bias"], params["head"]["bias"])
    out["pos"][0, 0, 0] = 123.0
    assert params["pos"][0, 0, 0] != 123.0


def test_clustering_error_is_small():
    params = make_params()
    out = decode(params, encode_params(params))
    for p in kernel_paths(params):
        w, wq = get(params, p), get(out, p)
        assert np.sqrt(np.mean((w - wq) ** 2)) < 0.1 * w.std()


def test_decode_with_faulted_levels():
    params = make_params()
    enc = encode_params(params)
    levels = apply_pattern(enc, generate_fault_pattern(enc, 0.2, seed=0))
    out = decode(params, enc, levels)
    changed = 0
    for p, (cb, idx) in enc.items():
        np.testing.assert_array_equal(get(out, p), cb[levels[p]])
        changed += np.sum(levels[p] != idx)
    assert changed > 0


def test_rejects_bad_k():
    with pytest.raises(ValueError):
        cluster_tensor(np.zeros((4, 4), np.float32), k=300)
