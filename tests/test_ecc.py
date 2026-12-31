from itertools import combinations, product

import numpy as np
import pytest

from vit_lora_jax.bitflips import bitflip_channel, flip_bits
from vit_lora_jax.clustering import cluster_tensor
from vit_lora_jax.ecc import (CODES, adapter_bits_per_weight, break_even, crossover, data_rates,
                              decode, encode, hamming_matrix, overhead, plane_noise,
                              ranked_planes, residual, sample_residual, secded_matrix,
                              syndrome_pmf)
from vit_lora_jax.levels import fault_energy


def _cols(h):
    return [int(sum(int(b) << i for i, b in enumerate(col))) for col in h.T]


@pytest.mark.parametrize("name,shape", [("SEC (71, 64)", (7, 71)), ("SECDED (39, 32)", (7, 39)),
                                        ("SECDED (72, 64)", (8, 72)),
                                        ("SECDED (137, 128)", (9, 137))])
def test_code_shapes_and_distances(name, shape):
    h = CODES[name]()
    assert h.shape == shape
    r = h.shape[0]
    np.testing.assert_array_equal(h[:, -r:], np.eye(r))           # systematic: H = [A | I]
    cols = _cols(h)
    assert 0 not in cols and len(set(cols)) == len(cols)          # every single error corrected
    if name.startswith("SECDED"):
        assert all(bin(c).count("1") % 2 for c in cols)
        # Every double error has a nonzero syndrome that matches no column: always detected.
        doubles = {a ^ b for a, b in combinations(cols, 2)}
        assert 0 not in doubles and not doubles & set(cols)


def test_encode_decode_roundtrip_and_single_errors():
    h = secded_matrix(64)
    data = np.random.default_rng(0).integers(0, 2, (5, 64))
    words = encode(h, data)
    assert not (words.astype(np.int64) @ h.T % 2).any()          # codewords have zero syndrome
    out, flagged = decode(h, words)
    np.testing.assert_array_equal(out, words)
    assert not flagged.any()
    for i in range(72):                                           # every single flip is undone
        out, flagged = decode(h, words ^ np.eye(72, dtype=np.uint8)[i])
        np.testing.assert_array_equal(out, words)
        assert not flagged.any()
    out, flagged = decode(h, words ^ np.eye(72, dtype=np.uint8)[[3, 50]].sum(axis=0, dtype=np.uint8))
    assert flagged.all()                                          # a double flip is flagged


def _brute(h, p):
    """residual() by enumerating all 2^n error patterns of a small code."""
    n = h.shape[1]
    q, detected, silent = np.zeros(n), 0.0, 0.0
    pmf = np.zeros(2 ** h.shape[0])
    for e in product((0, 1), repeat=n):
        e = np.array(e, dtype=np.uint8)
        pe = p ** e.sum() * (1 - p) ** (n - e.sum())
        out, flag = decode(h, e[None])
        s = int(((h.astype(np.int64) @ e % 2) << np.arange(h.shape[0])).sum())
        pmf[s] += pe
        q += pe * out[0]
        detected += pe * flag[0]
        silent += pe * (not flag[0] and out[0].any())
    return pmf, q, detected, silent


@pytest.mark.parametrize("make", [lambda: secded_matrix(4), lambda: hamming_matrix(4),
                                  lambda: hamming_matrix(6)])
@pytest.mark.parametrize("p", [0.0, 0.03, 0.3, 0.5])
def test_closed_form_matches_enumeration(make, p):
    h = make()
    pmf, q, detected, silent = _brute(h, p)
    np.testing.assert_allclose(syndrome_pmf(h, p), pmf, atol=1e-12)
    q2, d2, s2 = residual(h, p)
    np.testing.assert_allclose(q2, q, atol=1e-12)
    assert d2 == pytest.approx(detected, abs=1e-12)
    assert s2 == pytest.approx(silent, abs=1e-12)


def test_closed_form_matches_decoding_random_data():
    h = secded_matrix(64)
    q, detected, silent = residual(h, 0.02)
    sq, sd, ss = sample_residual(h, 0.02, 100_000, seed=3)
    assert sq[:64].mean() == pytest.approx(q[:64].mean(), rel=0.02)
    assert sd == pytest.approx(detected, rel=0.02)
    assert ss == pytest.approx(silent, rel=0.05)


def test_secded_residual_is_quadratic_and_sec_is_worse():
    p = 1e-5
    h = secded_matrix(64)
    # A data bit stays wrong when one of the other 71 bits also flipped: (n - 1) p^2.
    np.testing.assert_allclose(data_rates(h, p) / p ** 2, 71, rtol=1e-3)
    # SEC turns some double errors into triple errors, so it leaves more, despite n = 71.
    assert data_rates(hamming_matrix(64), p).mean() > 70 * p ** 2 * 1.01


def test_crossover():
    for make in CODES.values():
        h = make()
        x = crossover(h)
        assert data_rates(h, 0.9 * x).mean() < 0.9 * x
        assert data_rates(h, 1.1 * x).mean() > 1.1 * x


def test_per_bit_rates_in_bitflip_channel():
    p = 0.07
    np.testing.assert_allclose(bitflip_channel([p] * 4, "folded"), bitflip_channel(p, "folded"))
    np.testing.assert_allclose(bitflip_channel([0, p, 0, 0], "gray"),
                               bitflip_channel(p, "gray", protect=(0, 2, 3)))
    t = bitflip_channel([0.01, 0.2, 0.0, 0.5], "binary")
    np.testing.assert_allclose(t.sum(axis=1), 1)
    assert t[0, 2] == pytest.approx(0.99 * 0.2 * 1.0 * 0.5)
    with pytest.raises(ValueError):
        bitflip_channel([0.1, 1.2, 0, 0])


@pytest.fixture(scope="module")
def clustered():
    w = np.random.default_rng(0).standard_t(4, size=(128, 128))
    cb, idx = cluster_tensor(w)
    return w, cb.astype(np.float64), idx


@pytest.mark.parametrize("code", ["binary", "folded"])
def test_plane_noise_without_ecc_is_the_bitflip_noise(clustered, code):
    w, cb, idx = clustered
    assert plane_noise(w, cb, idx, 0.01, code) == pytest.approx(
        sum(fault_energy(w, cb, idx, bitflip_channel(0.01, code))), rel=1e-10)


def test_plane_noise_matches_injected_flips_through_the_code(clustered):
    """Store each bit plane in SECDED words of 64 weights, flip every stored bit, decode, and
    compare the mean weight noise with the closed form."""
    w, cb, idx = clustered
    h, p, planes, words = secded_matrix(64), 0.02, (3, 2), np.arange(16)
    flat = idx.ravel()
    energies = []
    for seed in range(30):
        rng = np.random.default_rng(seed)
        read = words[flat].copy()
        for b in range(4):
            bits = ((words[flat] >> b) & 1).reshape(-1, 64)
            if b in planes:
                sent = encode(h, bits)
                got, _ = decode(h, sent ^ (rng.random(sent.shape) < p))
                got = got[:, :64]
            else:
                got = bits ^ (rng.random(bits.shape) < p)
            read = (read & ~(1 << b)) | (got.ravel().astype(read.dtype) << b)
        energies.append(np.sum((cb[read] - cb[flat]) ** 2) / np.sum(w ** 2))
    expected = plane_noise(w, cb, idx, p, "binary", planes, h)
    assert np.mean(energies) == pytest.approx(expected, rel=0.03)
    # At 2% a word of 72 bits often holds two errors, so protecting the planes that carry most
    # of the noise removes little of it; at 0.1% it removes most of the protected planes' share.
    assert expected > 0.7 * plane_noise(w, cb, idx, p, "binary")
    assert plane_noise(w, cb, idx, 1e-3, "binary", planes, h) < 0.25 * plane_noise(
        w, cb, idx, 1e-3, "binary")


def test_break_even_rises_with_protection(clustered):
    w, cb, idx = clustered
    h = secded_matrix(64)
    cluster = np.sum((cb[idx] - w) ** 2) / np.sum(w ** 2)
    ranked = ranked_planes(cb, idx, "binary")
    assert ranked[0] == 3                                         # binary: the top bit costs most
    rates = [break_even(w, cb, idx, "binary", ranked[:n], h) for n in range(5)]
    assert all(a < b for a, b in zip(rates, rates[1:]))
    for n, p in enumerate(rates):
        assert plane_noise(w, cb, idx, p, "binary", ranked[:n], h) == pytest.approx(cluster,
                                                                                rel=1e-6)
    # The costliest plane alone buys more than the next three together, at a quarter of the cost.
    assert np.log(rates[1] / rates[0]) > np.log(rates[4] / rates[1])
    assert overhead(h, ranked[:1]) == pytest.approx(0.125)


def test_unprotected_sampler_agrees(clustered):
    """flip_bits from bitflips.py and plane_noise agree with no ECC."""
    w, cb, idx = clustered
    e = [np.sum((cb[flip_bits(idx, 0.02, "folded", seed=s)] - cb[idx]) ** 2) / np.sum(w ** 2)
         for s in range(20)]
    assert np.mean(e) == pytest.approx(plane_noise(w, cb, idx, 0.02, "folded"), rel=0.03)


def test_adapter_storage_matches_readme_counts():
    # 66,280 rank-4 adapter parameters over 1,780,608 clustered weights, at 16 bits each.
    assert adapter_bits_per_weight(4, 16) == pytest.approx(66_280 * 16 / 1_780_608)
