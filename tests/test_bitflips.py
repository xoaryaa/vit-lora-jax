from itertools import permutations

import numpy as np
import pytest

from vit_lora_jax.bitflips import (CODES, bit_energy, bitflip_channel, codewords, flip_bits,
                                   search_assignment, summary)
from vit_lora_jax.clustering import cluster_tensor
from vit_lora_jax.codebook import expected_noise
from vit_lora_jax.levels import fault_energy
from vit_lora_jax.perturb import perturbation


@pytest.fixture(scope="module")
def clustered():
    w = np.random.default_rng(0).standard_t(4, size=(192, 192))
    _, idx = cluster_tensor(w)
    n, total = (np.bincount(idx.ravel(), weights, minlength=16) for weights in (None, w.ravel()))
    return w, total / n, idx                          # exact float64 centroids of the K-means cells


@pytest.mark.parametrize("k", [2, 4, 16])
@pytest.mark.parametrize("code", CODES)
def test_codes_are_permutations(k, code):
    assert sorted(codewords(code, k)) == list(range(k))


def test_code_structure():
    i, top = np.arange(16), 8
    popcount = np.vectorize(lambda x: bin(x).count("1"))
    # Gray: neighbouring levels differ in exactly one bit, so an MLC level fault is one bit error.
    assert (popcount(codewords("gray")[1:] ^ codewords("gray")[:-1]) == 1).all()
    # Gray and folded: a flip of the top bit mirrors level i to level 15 - i.
    for code in ("gray", "folded"):
        w = codewords(code)
        np.testing.assert_array_equal(np.argsort(w)[w ^ top], 15 - i)
    # Folded: the low bits count outward from the middle on each side.
    np.testing.assert_array_equal(codewords("folded")[8:] & 7, np.arange(8))
    np.testing.assert_array_equal(codewords("folded")[7::-1] & 7, np.arange(8))
    with pytest.raises(ValueError):
        codewords("excess-3")
    with pytest.raises(ValueError):
        codewords("binary", 12)
    with pytest.raises(ValueError):
        bitflip_channel(0.1, code=[0, 1, 1, 3], k=4)                 # two levels share a word


def test_channel_by_hand():
    # K=4, binary: level 0 = 00 reads 01 (level 1) w.p. p(1-p), 11 (level 3) w.p. p^2, ...
    p = 0.1
    t = bitflip_channel(p, "binary", k=4)
    np.testing.assert_allclose(t[0], [(1 - p) ** 2, p * (1 - p), p * (1 - p), p ** 2])
    # Gray stores levels 0..3 as 00, 01, 11, 10: level 0 reads 11 = level 2 on a double flip.
    t = bitflip_channel(p, "gray", k=4)
    np.testing.assert_allclose(t[0], [(1 - p) ** 2, p * (1 - p), p ** 2, p * (1 - p)])
    # Protecting the top bit leaves only the low bit, so binary level 0 can only reach level 1.
    np.testing.assert_allclose(bitflip_channel(p, "binary", k=4, protect=(1,))[0], [1 - p, p, 0, 0])


@pytest.mark.parametrize("code", CODES)
def test_channel_is_a_symmetric_stochastic_matrix(code):
    t = bitflip_channel(0.07, code)
    np.testing.assert_allclose(t.sum(axis=1), 1)
    np.testing.assert_allclose(t, t.T)                # Hamming distance is symmetric
    np.testing.assert_allclose(bitflip_channel(0.0, code), np.eye(16))
    np.testing.assert_allclose(bitflip_channel(0.3, code, protect=range(4)), np.eye(16))


@pytest.mark.parametrize("code,protect", [("binary", ()), ("gray", (3,)), ("folded", (0, 2))])
def test_sampler_follows_the_channel(code, protect):
    # flip_bits works on the stored words, not on the channel, so this checks one against the other.
    per_level, p = 20_000, 0.2
    idx = np.repeat(np.arange(16), per_level).astype(np.uint8)
    read = flip_bits(idx, p, code, seed=1, protect=protect)
    freq = np.zeros((16, 16))
    np.add.at(freq, (idx, read), 1 / per_level)
    t = bitflip_channel(p, code, protect=protect)
    np.testing.assert_allclose(freq, t, atol=0.01)
    assert not freq[t == 0].any()


@pytest.mark.parametrize("code", CODES)
def test_closed_form_matches_injected_flips(clustered, code):
    w, cb, idx = clustered
    p, total = 0.02, np.sum(w ** 2)
    energy = [np.sum((cb[flip_bits(idx, p, code, seed=s)] - cb[idx]) ** 2) / total
              for s in range(40)]
    assert np.mean(energy) == pytest.approx(sum(fault_energy(w, cb, idx, bitflip_channel(p, code))),
                                            rel=0.05)
    # With K-means centroids, clustering and bit-flip noise add, as for level faults.
    cluster, _ = perturbation(w, cb, idx)
    assert expected_noise(w, cb, idx, bitflip_channel(p, code)) == pytest.approx(
        cluster + sum(fault_energy(w, cb, idx, bitflip_channel(p, code))), rel=1e-9)


@pytest.mark.parametrize("code", CODES)
def test_bit_energy_is_the_first_order_term(clustered, code):
    w, cb, idx = clustered
    p, total = 1e-6, np.sum(w ** 2)
    exact = sum(fault_energy(w, cb, idx, bitflip_channel(p, code)))
    e = bit_energy(cb, idx, code)
    assert exact / p == pytest.approx(e.sum() / total, rel=1e-4)
    # Protecting one bit removes that bit's term.
    b = int(e.argmax())
    left = sum(fault_energy(w, cb, idx, bitflip_channel(p, code, protect=(b,))))
    assert left / p == pytest.approx((e.sum() - e[b]) / total, rel=1e-4)


def test_binary_flips_on_a_uniform_codebook():
    # Equal gaps g: a flip of bit b always moves 2^b levels, so it costs 4^b g^2 at every level.
    g, n = 0.25, 100
    cb, idx = g * np.arange(16), np.repeat(np.arange(16), n)
    np.testing.assert_allclose(bit_energy(cb, idx, "binary"), 16 * n * g ** 2 * 4.0 ** np.arange(4))
    # Clustering a uniform cell costs g^2/12, so bit flips match it at p = 1/(12 * 85).
    u = np.random.default_rng(0).uniform(-1, 1, (192, 384))
    _, adjacent, per_code = summary(u, *cluster_tensor(u))
    assert per_code[0][0] == pytest.approx(1 / (12 * 85), rel=0.05)
    assert adjacent == pytest.approx(1 / 12, rel=0.05)


def test_natural_binary_is_optimal_for_a_uniform_codebook():
    # Crimmins et al. (1969), checked over all 8! mappings of a 3-bit uniform codebook.
    cb, idx = np.arange(8.0), np.repeat(np.arange(8), 10)
    best = bit_energy(cb, idx, "binary").sum()
    for words in permutations(range(8)):
        assert bit_energy(cb, idx, np.array(words)).sum() >= best - 1e-9
    assert bit_energy(cb, idx, "gray").sum() > best and bit_energy(cb, idx, "folded").sum() > best


def test_heavy_tails_favour_the_folded_code(clustered):
    w, cb, idx = clustered
    e = {code: bit_energy(cb, idx, code) for code in CODES}
    assert e["folded"].sum() < 0.5 * e["binary"].sum()
    # Under binary the top bit is the costly one; under folded it only mirrors around the middle,
    # where the levels are close together, and the next bit costs more.
    assert e["binary"].argmax() == 3
    assert e["folded"].argmax() == 2 and e["folded"][3] < 0.5 * e["folded"][2]


def test_search_is_never_worse_than_its_starting_codes(clustered):
    w, cb, idx = clustered
    words = search_assignment(cb, idx)
    assert sorted(words) == list(range(16))
    found = bit_energy(cb, idx, words).sum()
    assert all(found <= bit_energy(cb, idx, code).sum() * (1 + 1e-12) for code in CODES)
