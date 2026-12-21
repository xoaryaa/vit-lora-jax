import numpy as np
import pytest

from vit_lora_jax.clustering import cluster_tensor
from vit_lora_jax.faults import apply_pattern, generate_fault_pattern
from vit_lora_jax.repair import (best_adapter, energy, input_moments, noise_left,
                                 random_noise_ceiling, repair)


@pytest.fixture(scope="module")
def problem():
    """Noise D (24, 40) and inputs X (500, 24) concentrated in a few directions."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 24)) * np.arange(1, 25) ** -1.5
    x = x @ np.linalg.qr(rng.normal(size=(24, 24)))[0]
    return rng.normal(size=(24, 40)), x, x.T @ x / len(x)


def test_energy_is_the_mean_output_error(problem):
    d, x, moment = problem
    assert energy(d, moment) == pytest.approx(np.sum((x @ d) ** 2) / len(x))
    assert energy(d) == pytest.approx(np.sum(d ** 2))


@pytest.mark.parametrize("rank", [1, 4, 24])
def test_both_repairs_reach_the_eckart_young_bound(problem, rank):
    d, x, moment = problem
    for m, target in ((None, d), (moment, x @ d / np.sqrt(len(x)))):
        a, b = best_adapter(d, rank, m)
        assert a.shape == (24, rank) and b.shape == (rank, 40)
        tail = np.sum(np.linalg.svd(target, compute_uv=False)[rank:] ** 2)
        assert energy(d + a @ b, m) == pytest.approx(tail, abs=1e-9)


def test_each_repair_wins_only_at_its_own_goal(problem):
    d, _, moment = problem
    near_w, near_y = (d + np.matmul(*best_adapter(d, 4, m)) for m in (None, moment))
    assert energy(near_w) < energy(near_y)
    assert energy(near_y, moment) < energy(near_w, moment)


def test_white_inputs_make_the_two_repairs_equal(problem):
    d, _, _ = problem
    (a1, b1), (a2, b2) = best_adapter(d, 4), best_adapter(d, 4, 3.0 * np.eye(24))
    np.testing.assert_allclose(a1 @ b1, a2 @ b2, atol=1e-9)


@pytest.mark.parametrize("shape", [(192, 192), (192, 384)])
def test_real_fault_noise_is_as_incompressible_as_random_noise(shape):
    # Fault jumps depend on the stored level, so they are not i.i.d. by construction.
    cb, idx = cluster_tensor(np.random.default_rng(1).normal(size=shape))
    enc = {"w": (cb, idx)}
    noise = cb[apply_pattern(enc, generate_fault_pattern(enc, 0.5, 0))["w"]] - cb[idx]
    removed = 1 - energy(noise + np.matmul(*best_adapter(noise, 4))) / energy(noise)
    assert removed == pytest.approx(random_noise_ceiling(*shape, 4), rel=0.1)
    assert removed < 0.1


def test_ceiling_never_exceeds_one():
    assert random_noise_ceiling(192, 10, 10) == 1.0


def test_moments_and_repair_on_the_vit():
    pytest.importorskip("flax")
    import jax
    from flax import nnx

    from vit_lora_jax.clustering import kernel_paths
    from vit_lora_jax.model import ViT, patchify

    config = dict(patch=4, dim=24, depth=2, heads=3, mlp_dim=48, num_classes=4, img=16)
    model = ViT(rngs=nnx.Rngs(0), **config)
    clean = jax.tree.map(np.asarray, nnx.to_pure_dict(nnx.state(model, nnx.Param)))
    x = np.random.default_rng(0).normal(size=(8, 16, 16, 3)).astype(np.float32)
    moments = input_moments(clean, x, **config)

    assert set(moments) == set(kernel_paths(clean)) and len(moments) == 14
    patches = np.asarray(patchify(x, 4), dtype=np.float64).reshape(-1, 48)
    np.testing.assert_allclose(moments["embed", "kernel"], patches.T @ patches / len(patches))
    # q, k and v read the same input; the head sees one pooled row per image.
    q, v = (moments["blocks", 0, "attn", n, "kernel"] for n in "qv")
    np.testing.assert_array_equal(q, v)
    assert np.linalg.matrix_rank(moments["head", "kernel"]) <= 8

    rng = np.random.default_rng(1)
    stored = jax.tree.map(lambda p: p + 0.1 * rng.normal(size=p.shape).astype(np.float32), clean)
    assert noise_left(clean, stored, stored, moments) == pytest.approx((1, 1, 0))
    near_w = noise_left(clean, stored, repair(clean, stored, 2), moments)
    near_y = noise_left(clean, stored, repair(clean, stored, 2, moments), moments)
    assert near_w[0] < near_y[0] < 1 and near_y[1] < near_w[1] < 1
    # An optimal repair is a projection: what it adds is exactly what it removes.
    assert near_w[2] == pytest.approx(1 - near_w[0], rel=1e-4)
