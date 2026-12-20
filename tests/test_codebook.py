import numpy as np
import pytest

from vit_lora_jax.clustering import cluster_tensor, decode, encode_params
from vit_lora_jax.codebook import (assign, expected_noise, fault_aware_cluster, recenter,
                                   recenter_encoding, transition_matrix)
from vit_lora_jax.faults import apply_pattern, generate_fault_pattern
from vit_lora_jax.perturb import perturbation

PATH = ("w", "kernel")


@pytest.fixture(scope="module")
def clustered():
    # Heavy tails, so the fault-aware codebook is clearly different from K-means.
    w = np.random.default_rng(0).standard_t(4, size=(192, 192)).astype(np.float32)
    return w, *cluster_tensor(w)


def injected_noise(w, codebook, idx, p, seeds):
    """Measured relative noise of each fault pattern, using the real fault injector."""
    enc, w = {PATH: (codebook, idx)}, w.astype(np.float64)
    reads = (codebook[apply_pattern(enc, generate_fault_pattern(enc, p, s))[PATH]] for s in seeds)
    return np.array([np.sum((r - w) ** 2) for r in reads]) / np.sum(w ** 2)


@pytest.mark.parametrize("k", [2, 3, 16])
@pytest.mark.parametrize("p", [0.0, 0.3, 1.0])
def test_transition_matrix_matches_the_fault_injector(k, p):
    per_level = 20_000
    idx = np.repeat(np.arange(k), per_level).astype(np.uint8)
    enc = {PATH: (np.arange(k, dtype=np.float32), idx)}
    read = apply_pattern(enc, generate_fault_pattern(enc, p, seed=0))[PATH]
    freq = np.zeros((k, k))
    np.add.at(freq, (idx, read), 1 / per_level)
    t = transition_matrix(k, p)
    np.testing.assert_allclose(t.sum(axis=1), 1)
    np.testing.assert_allclose(freq, t, atol=0.02)
    assert not freq[t == 0].any()


def test_expected_noise_matches_the_fault_injector_off_the_centroids(clustered):
    # The shifted codebook has a cross term, which perturb.perturbation does not model.
    w, cb, idx = clustered
    for codebook in (cb, 0.8 * cb, recenter(w, cb, idx, 0.5)):
        measured = injected_noise(w, codebook, idx, 0.5, range(20)).mean()
        assert expected_noise(w, codebook, idx, 0.5) == pytest.approx(measured, rel=0.01)


def test_expected_noise_reduces_to_perturbation_at_the_centroids(clustered):
    # K-means stops at a tolerance, so move its codebook onto the exact centroids first.
    w, cb, idx = clustered
    centroids = recenter(w, cb, idx, 0.0)
    np.testing.assert_allclose(centroids, cb, atol=0.05)
    cluster, fault = perturbation(w, centroids, idx)
    assert expected_noise(w, centroids, idx, 0.1) == pytest.approx(cluster + 0.1 * fault, rel=1e-6)


def test_recentering_by_hand():
    # Levels hold {0}, {1} x 3, {8}. At p=1 every cell moves: level 0 and level 2 are read only
    # from level 1, and level 1 is read only from the ends, so it must decode to their mean.
    w, idx = np.array([0.0, 1, 1, 1, 8]), np.array([0, 1, 1, 1, 2])
    np.testing.assert_allclose(recenter(w, [0, 1, 8], idx, 1.0), [1, 4, 1])
    np.testing.assert_allclose(recenter(w, [9, 9, 9], idx, 0.0), [0, 1, 8])
    # p=0.5: level 2 is read by 0.5 of its own cell and 0.25 x 3 cells of level 1.
    np.testing.assert_allclose(recenter(w, [0, 1, 8], idx, 0.5)[2], (0.5 * 8 + 0.75) / 1.25)


def test_a_level_that_is_never_read_keeps_its_value():
    w, idx = np.array([1.0, 2.0]), np.array([0, 0])
    np.testing.assert_allclose(recenter(w, [0, 5, 7], idx, 0.0), [1.5, 5, 7])


@pytest.mark.parametrize("p", [0.01, 0.1, 0.5])
def test_recentered_codebook_is_the_optimum(clustered, p):
    w, cb, idx = clustered
    best = recenter(w, cb, idx, p).astype(np.float64)
    noise = expected_noise(w, best, idx, p)
    assert noise < expected_noise(w, cb, idx, p)
    for level in range(len(cb)):
        for step in (-0.05, 0.05):
            moved = best.copy()
            moved[level] += step
            assert expected_noise(w, moved, idx, p) > noise


def test_assign_picks_the_best_level_for_each_weight(clustered):
    w, cb, _ = clustered
    some = w.ravel()[:50]
    got = assign(some, cb, 0.3)
    t, c = transition_matrix(len(cb), 0.3), cb.astype(np.float64)
    for x, level in zip(some, got):
        assert level == np.argmin([t[i] @ (c - x) ** 2 for i in range(len(c))])
    # Without faults this is plain nearest-centroid assignment.
    np.testing.assert_array_equal(assign(some, cb, 0.0),
                                  np.abs(some[:, None] - cb).argmin(axis=1))


@pytest.mark.parametrize("p", [0.1, 0.5])
def test_each_stage_lowers_the_injected_noise_for_every_pattern(clustered, p):
    w, cb, idx = clustered
    seeds = range(100, 105)
    kmeans = injected_noise(w, cb, idx, p, seeds)
    recentered = injected_noise(w, recenter(w, cb, idx, p), idx, p, seeds)
    joint = injected_noise(w, *fault_aware_cluster(w, p), p, seeds)
    assert (recentered < kmeans).all() and (joint < recentered).all()


def test_wrong_fault_rate_can_be_worse_than_kmeans(clustered):
    # The codebook is a bet on p: built for 50% faults, it hurts a nearly clean memory.
    w, cb, idx = clustered
    assert (expected_noise(w, recenter(w, cb, idx, 0.5), idx, 0.01)
            > 1.2 * expected_noise(w, cb, idx, 0.01))


def test_recentered_encoding_reuses_indices_and_fault_patterns():
    rng = np.random.default_rng(2)
    params = {"fc1": {"kernel": rng.laplace(size=(48, 96)).astype(np.float32),
                      "bias": np.zeros(96, np.float32)},
              "head": {"kernel": rng.normal(size=(48, 10)).astype(np.float32)}}
    enc = encode_params(params)
    new = recenter_encoding(params, enc, 0.5)
    for path in enc:
        assert new[path][1] is enc[path][1]              # no stored cell is rewritten
        assert new[path][0].dtype == np.float32 and new[path][0].shape == enc[path][0].shape
    old_pattern, new_pattern = (generate_fault_pattern(e, 0.5, 132) for e in (enc, new))
    for path in enc:
        np.testing.assert_array_equal(old_pattern[path][1], new_pattern[path][1])

    def error(encoding):
        faulty = decode(params, encoding, apply_pattern(encoding, old_pattern))
        return np.sum((faulty["fc1"]["kernel"] - params["fc1"]["kernel"]) ** 2)
    assert error(new) < error(enc)
