import numpy as np
import pytest

from vit_lora_jax.clustering import cluster_tensor
from vit_lora_jax.codebook import expected_noise, transition_matrix
from vit_lora_jax.faults import apply_pattern, count_faulted
from vit_lora_jax.levels import (adjacent_channel, at_mean_rate, compare, fault_energy,
                                 generate_channel_pattern, mean_rate, profiles, protection)
from vit_lora_jax.perturb import perturbation

PATH = ("w", "kernel")


@pytest.fixture(scope="module")
def clustered():
    w = np.random.default_rng(0).standard_t(4, size=(192, 192))
    _, idx = cluster_tensor(w)
    n, total = (np.bincount(idx.ravel(), weights, minlength=16) for weights in (None, w.ravel()))
    return w, total / n, idx                          # exact float64 centroids of the K-means cells


def drawn(k, t, per_level=20_000, seed=0):
    """Empirical channel from the sampler, by writing per_level cells at every level."""
    idx = np.repeat(np.arange(k), per_level).astype(np.uint8)
    enc = {PATH: (np.arange(k, dtype=np.float32), idx)}
    read = apply_pattern(enc, generate_channel_pattern(enc, t, seed))[PATH]
    freq = np.zeros((k, k))
    np.add.at(freq, (idx, read), 1 / per_level)
    return freq


@pytest.mark.parametrize("k", [2, 3, 16])
@pytest.mark.parametrize("p", [0.0, 0.3, 1.0])
def test_uniform_profile_is_the_existing_fault_model(k, p):
    np.testing.assert_allclose(adjacent_channel(np.full(k, p)), transition_matrix(k, p))


def test_adjacent_channel_by_hand():
    t = adjacent_channel([0.2, 0.5, 0.1], up=[0.0, 1.0, 1.0])
    # Level 0 cannot go down, so it goes up; level 2 cannot go up, so it goes down.
    np.testing.assert_allclose(t, [[0.8, 0.2, 0], [0, 0.5, 0.5], [0, 0.1, 0.9]])
    with pytest.raises(ValueError):
        adjacent_channel([0.5, 1.5])


@pytest.mark.parametrize("t", [
    np.random.default_rng(1).dirichlet(np.ones(4), size=4),              # any channel at all
    adjacent_channel(0.3 * (np.arange(16) > 0), up=0.0),                 # downward drift
])
def test_sampler_follows_the_channel(t):
    freq = drawn(len(t), t)
    np.testing.assert_allclose(freq, t, atol=0.02)
    assert not freq[t == 0].any()


def test_sampler_is_seeded_and_records_only_changed_cells():
    rng = np.random.default_rng(3)
    enc = {PATH: (np.arange(16, dtype=np.float32), rng.integers(0, 16, (64, 64)).astype(np.uint8)),
           ("head", "kernel"): (np.arange(16, dtype=np.float32),
                                rng.integers(0, 16, (64, 10)).astype(np.uint8))}
    t = adjacent_channel(np.linspace(0, 0.4, 16), up=0.3)
    a, b = (generate_channel_pattern(enc, t, 9) for _ in range(2))
    for path, (_, idx) in enc.items():
        np.testing.assert_array_equal(a[path][0], b[path][0])
        np.testing.assert_array_equal(a[path][1], b[path][1])
        pos, after = a[path]
        assert (idx.reshape(-1)[pos] != after).all()
    expected = sum(idx.size * mean_rate(t, idx) for _, idx in enc.values())
    assert abs(count_faulted(a) - expected) < 5 * np.sqrt(expected)


def test_sampler_rejects_a_bad_channel():
    enc = {PATH: (np.arange(3, dtype=np.float32), np.zeros((4, 4), np.uint8))}
    with pytest.raises(ValueError):
        generate_channel_pattern(enc, np.full((3, 3), 0.5), 0)        # rows sum to 1.5
    with pytest.raises(ValueError):
        generate_channel_pattern(enc, transition_matrix(4, 0.1), 0)   # 4 levels, codebook 3


def test_mean_rate_scaling():
    idx = np.array([0] * 90 + [1] * 10)
    rates = at_mean_rate([0.0, 1.0], idx, 0.05)
    np.testing.assert_allclose(rates, [0, 0.5])
    assert mean_rate(adjacent_channel(rates), idx) == pytest.approx(0.05)
    with pytest.raises(ValueError):
        at_mean_rate([0.0, 1.0], idx, 0.2)            # would need level 1 to fault with rate 2
    with pytest.raises(ValueError):
        at_mean_rate([0.0, 0.0, 1.0], idx, 0.01)      # no stored cell can fault


@pytest.mark.parametrize("name", list(profiles()))
def test_energies_add_for_any_channel(clustered, name):
    # The perturb.py result, for level-dependent channels: no cross term at the centroids.
    w, cb, idx = clustered
    profile, up = profiles()[name]
    t = adjacent_channel(at_mean_rate(profile, idx, 0.01), up)
    cluster, _ = perturbation(w, cb, idx)
    assert expected_noise(w, cb, idx, t) == pytest.approx(cluster + sum(fault_energy(w, cb, idx, t)),
                                                          rel=1e-9)


def test_fault_energy_matches_injected_faults(clustered):
    w, cb, idx = clustered
    t = adjacent_channel(np.where(np.arange(16) < 3, 0.6, 0.05), up=0.8)
    enc, total = {PATH: (cb, idx)}, np.sum(w ** 2)
    clean = cb[idx]
    d = np.array([cb[apply_pattern(enc, generate_channel_pattern(enc, t, s))[PATH]] - clean
                  for s in range(40)])
    bias, var = fault_energy(w, cb, idx, t)
    assert np.mean(np.sum(d ** 2, axis=(1, 2))) / total == pytest.approx(bias + var, rel=0.02)
    # The mean over 40 patterns keeps the bias and 1/40 of the variance.
    assert np.sum(d.mean(axis=0) ** 2) / total == pytest.approx(bias + var / 40, rel=0.15)
    assert bias > var / 40


def test_symmetric_faults_are_biased_only_by_unequal_gaps(clustered):
    w, cb, idx = clustered
    rates = np.full(16, 0.2)
    rates[[0, -1]] = 0                                  # nothing can bounce off an end
    t = adjacent_channel(rates)
    bias, var = fault_energy(w, 0.1 * np.arange(16), idx, t)          # equal gaps
    assert bias == pytest.approx(0, abs=1e-15) and var > 0
    # K-means gaps widen outward, so a symmetric move has mean r (g_up - g_down) / 2.
    bias, var = fault_energy(w, cb, idx, t)
    g = np.diff(cb)
    m = np.r_[0, 0.1 * (g[1:] - g[:-1]), 0]
    n = np.bincount(idx.ravel(), minlength=16)
    assert bias == pytest.approx(n @ m ** 2 / np.sum(w ** 2), rel=1e-9)
    assert 0 < bias < 0.01 * var


@pytest.mark.parametrize("r", [0.01, 0.1, 0.7])
def test_one_way_drift_has_bias_share_equal_to_its_rate(clustered, r):
    w, cb, idx = clustered
    bias, var = fault_energy(w, cb, idx, adjacent_channel(r * (np.arange(16) > 0), up=0.0))
    assert bias / (bias + var) == pytest.approx(r, rel=1e-9)


def test_outer_levels_carry_much_more_than_their_share(clustered):
    w, cb, idx = clustered
    rows = protection(cb, idx)
    for m, cells, energy in rows:
        assert energy > 5 * cells
    assert [r[1] for r in rows] == sorted(r[1] for r in rows)
    # Uniform weights cluster into equal gaps, so every level carries just its share of cells.
    u = np.random.default_rng(0).uniform(-1, 1, (192, 192))
    for m, cells, energy in protection(*cluster_tensor(u)):
        assert energy == pytest.approx(cells, rel=0.1)


def test_profile_comparison(clustered):
    w, cb, idx = clustered
    rows = {name: rest for name, *rest in compare(w, cb, idx, 0.01)}
    assert rows["uniform"][0] == 1.0
    assert rows["outer 4 levels 10x"][0] > 2 > 1 > rows["inner 12 levels 10x"][0]
    assert rows["drift toward the middle"][0] < 1          # outer cells only take inner gaps
    for energy, share, gain in rows.values():
        assert share < 0.05 and gain < 1e-6                # recentering never hurts
