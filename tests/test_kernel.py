"""Tests for the fused 4-bit decode + matmul Pallas kernel (CPU: interpret mode and T4 lowering)."""

import numpy as np
import pytest

jnp = pytest.importorskip("jax.numpy")
pytest.importorskip("jax.experimental.pallas")

from vit_lora_jax import clustering, cost, faults, kernel  # noqa: E402


def _case(rng, m, k, n, levels=16):
    x = rng.standard_normal((m, k), np.float32)
    idx = rng.integers(0, levels, (k, n))
    cb = np.sort(rng.standard_normal(levels)).astype(np.float32)
    return x, idx, cb


def _max_err(a, b):
    return float(jnp.max(jnp.abs(a - b)) / (jnp.max(jnp.abs(b)) + 1e-12))


def test_pack_round_trip_and_layout():
    rng = np.random.default_rng(0)
    idx = rng.integers(0, 16, (10, 7))
    packed = kernel.pack(idx)
    assert packed.shape == (5, 7) and packed.dtype == np.uint8
    np.testing.assert_array_equal(kernel.unpack(packed), idx)
    # byte i holds row i (low nibble) and row i + K/2 (high nibble)
    np.testing.assert_array_equal(packed[2] & 0xF, idx[2])
    np.testing.assert_array_equal(packed[2] >> 4, idx[7])


@pytest.mark.parametrize("bad", [np.zeros((3, 4), int), np.full((4, 4), 16), -np.ones((4, 4), int),
                                 np.zeros(4, int)])
def test_pack_rejects_what_does_not_fit(bad):
    with pytest.raises(ValueError):
        kernel.pack(bad)


def test_pad_codebook_never_changes_selected_values():
    cb = kernel.pad_codebook([0.5, -1.0, 2.0, 3.0])
    assert cb.shape == (16,)
    np.testing.assert_array_equal(cb[:4], [0.5, -1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        kernel.pad_codebook(np.zeros(17))


@pytest.mark.parametrize("m,k,n", [
    (64, 192, 192),    # q/k/v/o, one image
    (100, 192, 384),   # fc1, rows not a multiple of the block
    (256, 384, 192),   # fc2
    (3, 192, 10),      # head: fewer rows and columns than a block
    (64, 32, 16),      # a single K chunk
])
@pytest.mark.parametrize("with_lora", [False, True])
def test_interpret_matches_decode_then_matmul(m, k, n, with_lora):
    rng = np.random.default_rng(m + k + n)
    x, idx, cb = _case(rng, m, k, n)
    lora = None
    if with_lora:
        lora = (rng.standard_normal((m, 4), np.float32), rng.standard_normal((4, n), np.float32))
    got = kernel.decode_matmul(x, kernel.pack(idx), cb, lora, interpret=True)
    assert got.shape == (m, n)
    assert _max_err(got, kernel.reference(x, idx, cb, lora)) < 1e-5


def test_fewer_than_16_levels():
    rng = np.random.default_rng(1)
    x, idx, cb = _case(rng, 32, 64, 32, levels=4)
    got = kernel.decode_matmul(x, kernel.pack(idx), cb, interpret=True)
    assert _max_err(got, kernel.reference(x, idx, cb)) < 1e-5


def test_faulty_clustered_layer_matches_the_decoded_params():
    """Faults change stored indices only, so the kernel needs nothing to serve a faulty model."""
    rng = np.random.default_rng(2)
    params = {"layer": {"kernel": rng.standard_normal((192, 64)).astype(np.float32) * 0.05}}
    encoding = clustering.encode_params(params)
    levels = faults.apply_pattern(encoding, faults.generate_fault_pattern(encoding, 0.5, seed=3))
    path = ("layer", "kernel")
    codebook, clean = encoding[path]
    assert (levels[path] != clean).any()
    x = rng.standard_normal((64, 192), np.float32)
    want = x @ clustering.decode(params, encoding, levels)["layer"]["kernel"]
    got = kernel.decode_matmul(x, kernel.pack(levels[path]), codebook, interpret=True)
    assert _max_err(got, want) < 1e-5


def test_patch_embedding_needs_and_gets_padding():
    rng = np.random.default_rng(4)
    x, idx, cb = _case(rng, 64, 48, 192)
    with pytest.raises(ValueError, match="pad_k"):
        kernel.decode_matmul(x, kernel.pack(idx), cb, interpret=True)
    xp, idxp = kernel.pad_k(x, idx)
    assert xp.shape == (64, 64) and idxp.shape == (64, 192)
    got = kernel.decode_matmul(xp, kernel.pack(idxp), cb, interpret=True)
    assert _max_err(got, kernel.reference(x, idx, cb)) < 1e-5


def test_shape_mismatches_are_rejected():
    rng = np.random.default_rng(5)
    x, idx, cb = _case(rng, 16, 64, 32)
    with pytest.raises(ValueError):
        kernel.decode_matmul(x[:, :32], kernel.pack(idx), cb, interpret=True)
    with pytest.raises(ValueError):
        kernel.decode_matmul(x, kernel.pack(idx), cb, (np.zeros((16, 4)), np.zeros((4, 31))),
                             interpret=True)


def test_every_vit_linear_lowers_to_triton_for_a_t4():
    """Every op in the kernel has a Triton lowering at these shapes (no GPU needed)."""
    shapes = {(rows, d_in + (-d_in % 32), d_out)
              for _, rows, d_in, d_out in cost.linear_layers(batch=2)}
    assert len(shapes) == 5   # embed (padded), q/k/v/o, fc1, fc2, head
    for m, k, n in sorted(shapes):
        for rank in (None, 4):
            text = kernel.lower_for_t4(m, k, n, rank=rank)
            assert "xla.gpu.triton" in text


def test_tile_bytes_reduces_to_cost_linear_with_one_tile():
    # One block covering the whole output: every operand is read once, as cost.linear counts.
    assert kernel.tile_bytes(64, 192, 192, block_m=64, block_n=256) == \
        cost.linear("", 64, 192, 192, "4bit").bytes


def test_tile_bytes_grows_with_the_number_of_tiles():
    m, k, n = 16384, 192, 384
    small, large = (kernel.tile_bytes(m, k, n, block_m=b, block_n=b) for b in (64, 128))
    assert small > large > cost.linear("", m, k, n, "4bit").bytes
    # x is read once per column block and dominates at this many rows.
    assert small - 4 * m * n == pytest.approx((m // 64) * (k * n // 2 + 64) + (n // 64) * 4 * m * k)


def test_decode_share():
    assert kernel.decode_share(64) == pytest.approx(15 / 64)
    assert kernel.decode_share(16) == pytest.approx(8 * kernel.decode_share(128))
