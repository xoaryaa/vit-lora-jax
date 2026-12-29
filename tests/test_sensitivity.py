import numpy as np
import pytest

from vit_lora_jax.clustering import cluster_tensor, kernel_paths
from vit_lora_jax.faults import apply_pattern, count_faulted, generate_fault_pattern
from vit_lora_jax.perturb import level_fault_energy
from vit_lora_jax.sensitivity import (GROUPS, cell_moments, cell_scores, fisher_diag,
                                      kl_and_flips, layer_type, logits_fn, protect)

jax = pytest.importorskip("jax")
jnp = jax.numpy

TINY = dict(patch=8, dim=24, depth=2, heads=2, mlp_dim=40, num_classes=5)


@pytest.fixture(scope="module")
def encoding():
    rng = np.random.default_rng(0)
    return {("a", "kernel"): cluster_tensor(rng.normal(size=(40, 30)), k=8),
            ("b", "kernel"): cluster_tensor(rng.standard_t(4, size=(30, 20)), k=8)}


def test_moments_match_sampled_jumps(encoding):
    cb, idx = encoding[("b", "kernel")]
    enc = {"w": (cb, idx)}
    jumps = np.stack([cb[apply_pattern(enc, generate_fault_pattern(enc, 1.0, s))["w"]] - cb[idx]
                      for s in range(400)]).astype(np.float64)
    mean, second = cell_moments(cb, idx)
    np.testing.assert_allclose(jumps.mean(0), mean, atol=4 * np.abs(jumps).max() / 20)
    np.testing.assert_allclose((jumps ** 2).mean(0), second, rtol=0.25)
    for level in (0, len(cb) - 1):                 # boundary cells always move inward
        cells = idx == level
        np.testing.assert_allclose(jumps[:, cells], np.broadcast_to(mean[cells], (400, cells.sum())),
                                   rtol=1e-6)


def test_moments_agree_with_perturb(encoding):
    for cb, idx in encoding.values():
        counts = np.bincount(idx.ravel(), minlength=len(cb))
        assert np.sum(cell_moments(cb, idx)[1]) == pytest.approx(counts @ level_fault_energy(cb))
    # Equal gaps: inner cells have zero mean jump, so only the boundary is biased.
    mean, second = cell_moments(np.arange(5.0), np.arange(5))
    np.testing.assert_array_equal(mean, [1, 0, 0, 0, -1])
    np.testing.assert_array_equal(second, np.ones(5))


@pytest.fixture(scope="module")
def softmax_regression():
    rng = np.random.default_rng(1)
    params = {"w": jnp.asarray(rng.normal(size=(6, 4)) * 0.7), "b": jnp.asarray(rng.normal(size=4))}
    return params, jnp.asarray(rng.normal(size=(300, 6))), lambda w, x: x @ w["w"] + w["b"]


def test_fisher_of_softmax_regression_is_closed_form(softmax_regression):
    params, x, logits = softmax_regression
    fisher = fisher_diag(logits, params, x, batch=7)          # 300 is not a multiple of 7
    p = np.asarray(jax.nn.softmax(logits(params, x)), dtype=np.float64)
    var = p * (1 - p)                                         # per input and class
    xs = np.asarray(x, dtype=np.float64)
    np.testing.assert_allclose(fisher["w"], (xs ** 2).T @ var / len(xs), rtol=1e-4)
    np.testing.assert_allclose(fisher["b"], var.mean(0), rtol=1e-4)


def test_expected_kl_is_half_fisher_times_noise(softmax_regression):
    params, x, logits = softmax_regression
    fisher = fisher_diag(logits, params, x)
    rng, eps = np.random.default_rng(2), 0.02
    kls = []
    for _ in range(200):
        noisy = jax.tree.map(lambda a: a + eps * rng.choice([-1.0, 1.0], size=a.shape), params)
        kls.append(kl_and_flips(logits, params, noisy, x)[0])
    predicted = 0.5 * eps ** 2 * sum(np.sum(f) for f in fisher.values())
    assert np.mean(kls) == pytest.approx(predicted, rel=0.05)
    assert kl_and_flips(logits, params, params, x) == (pytest.approx(0, abs=1e-7), 0.0)


def test_protect_removes_exactly_the_top_cells(encoding):
    pattern = generate_fault_pattern(encoding, 1.0, 0)        # every cell faulted
    scores = cell_scores(encoding)
    same = protect(pattern, scores, 0.0)
    assert all(np.array_equal(same[q][i], pattern[q][i]) for q in pattern for i in (0, 1))
    assert count_faulted(protect(pattern, scores, 1.0)) == 0
    total = sum(s.size for s in scores.values())
    kept = protect(pattern, scores, 0.1)
    assert count_faulted(kept) == total - round(0.1 * total)
    # Every protected cell scores at least as high as every cell left faulty.
    left = np.concatenate([np.ravel(scores[q])[kept[q][0]] for q in kept])
    gone = np.concatenate([np.delete(np.ravel(scores[q]), kept[q][0]) for q in kept])
    assert gone.min() >= left.max()
    # The surviving faults are untouched.
    for q in kept:
        lookup = dict(zip(*pattern[q]))
        assert all(lookup[i] == a for i, a in zip(*kept[q]))


def test_energy_protection_takes_whole_levels_widest_gaps_first(encoding):
    path = ("b", "kernel")
    cb, idx = encoding[path]
    top = np.argsort(-level_fault_energy(cb))[:2]              # the two costliest levels
    pattern = generate_fault_pattern({path: (cb, idx)}, 1.0, 0)
    kept = protect(pattern, {path: cell_scores({path: (cb, idx)})[path]}, np.isin(idx, top).mean())
    left = idx.ravel()[kept[path][0]]
    assert not np.isin(left, top).any() and len(left) == np.sum(~np.isin(idx, top))
    # Student t weights: the costliest levels are next to the widest gaps, at the ends.
    assert set(top) <= {0, 1, len(cb) - 2, len(cb) - 1}


def test_fisher_scores_scale_energy_per_cell(encoding):
    fisher = {"a": {"kernel": np.full((40, 30), 2.0)}, "b": {"kernel": np.zeros((30, 20))}}
    energy, damage = cell_scores(encoding), cell_scores(encoding, fisher)
    np.testing.assert_allclose(damage[("a", "kernel")], energy[("a", "kernel")])
    assert not np.any(damage[("b", "kernel")])


def test_logits_fn_matches_the_model_and_layer_types_cover_it():
    from flax import nnx

    from vit_lora_jax.model import ViT, model_from

    model = ViT(rngs=nnx.Rngs(0), **TINY)
    params = jax.tree.map(np.asarray, nnx.to_pure_dict(nnx.state(model, nnx.Param)))
    x = jnp.asarray(np.random.default_rng(3).normal(size=(2, 32, 32, 3)), dtype=jnp.float32)
    logits = logits_fn(params, **TINY)
    np.testing.assert_allclose(jax.jit(logits)(params, x), model_from(params, **TINY)(x),
                               rtol=1e-5, atol=1e-5)
    types = [layer_type(p) for p in kernel_paths(params)]
    assert sorted(set(types)) == sorted(GROUPS)
    assert types.count("q") == TINY["depth"]
