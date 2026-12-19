import pickle
from pathlib import Path

import numpy as np
import pytest

from vit_lora_jax.clustering import cluster_tensor, decode, encode_params
from vit_lora_jax.faults import apply_pattern, generate_fault_pattern
from vit_lora_jax.perturb import (layer_table, level_fault_energy, main, perturbation,
                                  sweep_table)

PATH = ("w", "kernel")
RESULTS = Path(__file__).parents[1] / "results"


@pytest.fixture(scope="module")
def clustered():
    w = np.random.default_rng(0).normal(size=(192, 192)).astype(np.float32)
    return w, *cluster_tensor(w)


def faulted(codebook, idx, p, seed):
    enc = {PATH: (codebook, idx)}
    levels = apply_pattern(enc, generate_fault_pattern(enc, p, seed))[PATH]
    return codebook[levels].astype(np.float64)


def test_level_energy_by_hand():
    # Gaps 1, 2, 4: the end levels have one neighbour, the others average two.
    np.testing.assert_allclose(level_fault_energy([0, 1, 3, 7]), [1, 2.5, 10, 16])


@pytest.mark.parametrize("p", [0.1, 0.5])
def test_closed_form_matches_the_fault_injector(clustered, p):
    w, cb, idx = clustered
    clean = cb[idx].astype(np.float64)
    sampled = np.mean([np.sum((faulted(cb, idx, p, s) - clean) ** 2) for s in range(20)])
    _, fault = perturbation(w, cb, idx)
    assert sampled / np.sum(w.astype(np.float64) ** 2) == pytest.approx(p * fault, rel=0.01)


def test_clustering_and_fault_energy_add_only_at_the_centroids(clustered):
    w, cb16, idx16 = clustered
    w = w.astype(np.float64)

    def cross_term(codebook, idx):
        """2 * sum(e * E[d]) relative to the two energies; zero means they simply add."""
        g = np.diff(codebook.astype(np.float64))
        jump = np.concatenate([[g[0]], (g[1:] - g[:-1]) / 2, [-g[-1]]])
        cross = 2 * np.sum((codebook[idx] - w) * jump[idx]) / np.sum(w ** 2)
        return abs(cross) / sum(perturbation(w, codebook, idx))

    assert cross_term(cb16, idx16) < 1e-3
    # With K=2 every jump goes inward, so the coupling is strongest. It is still zero at the
    # centroids, but not once the codebook is stretched off them.
    cb2, idx2 = cluster_tensor(w, k=2)
    assert cross_term(cb2, idx2) < 1e-3
    assert cross_term(1.2 * cb2, idx2) > 0.1


def test_break_even_is_one_twelfth_for_uniform_cells():
    k, per_cell = 16, 1001
    cb = np.arange(k) + 0.5
    offsets = (np.arange(per_cell) + 0.5) / per_cell - 0.5
    idx = np.repeat(np.arange(k), per_cell)
    cluster, fault = perturbation(cb[idx] + np.tile(offsets, k), cb, idx)
    assert cluster / fault == pytest.approx(1 / 12, rel=1e-5)


@pytest.mark.parametrize("draw", ["uniform", "normal", "laplace"])
def test_break_even_barely_depends_on_the_distribution(draw):
    w = getattr(np.random.default_rng(1), draw)(size=(192, 192))
    w = w - w.mean()
    cluster, fault = perturbation(w, *cluster_tensor(w))
    assert cluster / fault == pytest.approx(1 / 12, rel=0.15)


def test_relative_energy_does_not_depend_on_weight_scale(clustered):
    w, cb, idx = clustered
    np.testing.assert_allclose(perturbation(64 * w, 64 * cb, idx), perturbation(w, cb, idx))


def test_one_outlier_lowers_the_break_even_rate(clustered):
    # The outlier takes a centroid for itself, and every fault on the level below it can now
    # jump across the empty gap.
    w, cb, idx = clustered
    w_out = w.copy()
    w_out[0, 0] = 40.0
    cluster, fault = perturbation(w, cb, idx)
    cluster_out, fault_out = perturbation(w_out, *cluster_tensor(w_out))
    assert cluster_out / fault_out < 0.5 * cluster / fault


def test_layer_table_and_cli_on_saved_pickles(tmp_path, capsys):
    rng = np.random.default_rng(2)
    params = {"blocks": {0: {"fc1": {"kernel": rng.normal(size=(24, 48)), "bias": np.zeros(48)}}},
              "head": {"kernel": rng.normal(size=(24, 10)), "bias": np.zeros(10)}}
    enc = encode_params(params)
    table = layer_table(params, enc)
    assert set(table) == set(enc)
    w, w_hat = params["head"]["kernel"], decode(params, enc)["head"]["kernel"]
    assert table["head", "kernel"][0] == pytest.approx(np.sum((w_hat - w) ** 2) / np.sum(w ** 2))

    files = [tmp_path / "vit_base.pkl", tmp_path / "encoding_k16.pkl"]
    for f, obj in zip(files, (params, enc)):
        f.write_bytes(pickle.dumps(obj))
    main([str(f) for f in files])
    out = capsys.readouterr().out
    assert "blocks.0.fc1" in out and "head" in out


def test_sweep_prediction_is_calibrated_only_at_zero_faults():
    rows = sweep_table(RESULTS)
    assert [r[0] for r in rows] == [0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
    assert rows[0][1] == 1 and rows[0][2] == rows[0][3]
    # README claim: the prediction is never more than 1.4x off.
    assert all(1 / 1.4 < predicted / measured < 1.4 for _, _, predicted, measured in rows)
