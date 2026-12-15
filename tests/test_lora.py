import numpy as np
import pytest

pytest.importorskip("flax")

import jax
import jax.numpy as jnp
from flax import nnx

from vit_lora_jax.lora import FROZEN, LoRALinear, adapter_count, attach_lora, fold, fold_params
from vit_lora_jax.model import ViT, model_from, param_count

TINY = dict(patch=4, dim=24, depth=2, heads=3, mlp_dim=48, num_classes=10, img=16)


def images(n, seed=0):
    return jnp.asarray(np.random.default_rng(seed).normal(size=(n, 16, 16, 3)), dtype=jnp.float32)


def tiny_pair(seed=0, **lora):
    """A tiny ViT and an independent LoRA-wrapped copy with the same base weights."""
    base = ViT(rngs=nnx.Rngs(seed), **TINY)
    params = nnx.to_pure_dict(nnx.state(base, nnx.Param))
    return base, attach_lora(model_from(params, **TINY), **lora)


def randomize_b(model, seed=1):
    """Give every B a nonzero value, as if the adapters had been trained."""
    rng = np.random.default_rng(seed)
    for _, m in nnx.iter_modules(model):
        if isinstance(m, LoRALinear):
            m.b[...] = jnp.asarray(rng.normal(scale=0.1, size=m.b.shape), jnp.float32)


def loss(model, x, y):
    logits = model(x)
    return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(logits), y[:, None], axis=1))


def test_default_config_adapter_count():
    # Shapes only: rank 4 on 38 layers gives 4 * sum(d_in + d_out) adapter scalars.
    m = attach_lora(ViT(rngs=nnx.Rngs(0)))
    assert sum(isinstance(mod, LoRALinear) for _, mod in nnx.iter_modules(m)) == 38
    assert adapter_count(m) == 66_280
    assert param_count(m, FROZEN) == 1_806_154          # base weights are unchanged in size


def test_fresh_adapters_do_not_change_the_function():
    base, lora = tiny_pair()
    x = images(4)
    np.testing.assert_array_equal(np.asarray(lora(x)), np.asarray(base(x)))   # B = 0 exactly


@pytest.mark.parametrize("rank,alpha", [(4, 4.0), (2, 8.0)])
def test_fold_matches_unmerged(rank, alpha):
    _, lora = tiny_pair(rank=rank, alpha=alpha)
    randomize_b(lora)
    x = images(4, seed=2)
    folded = model_from(fold(lora), **TINY)
    unmerged = np.asarray(lora(x))
    np.testing.assert_allclose(np.asarray(folded(x)), unmerged, rtol=1e-5, atol=1e-5)
    # The adapters must actually matter, otherwise the check above proves nothing.
    assert np.abs(unmerged - np.asarray(model_from(fold_params(
        nnx.to_pure_dict(nnx.state(lora)), 0.0), **TINY)(x))).max() > 1e-3


def test_fold_rejects_plain_model():
    with pytest.raises(ValueError):
        fold(ViT(rngs=nnx.Rngs(0), **TINY))


def test_only_b_gets_gradient_at_init():
    # With B = 0, dL/dA = scale * x^T (dL/dy) B^T = 0, so the first step only moves B.
    # A must still be random: if A were zero too, dL/dB = scale * (x A)^T dL/dy would also
    # be zero and the adapters could never leave zero.
    _, lora = tiny_pair()
    x, y = images(8, seed=3), jnp.arange(8) % 10
    grads = nnx.grad(loss, argnums=nnx.DiffState(0, nnx.LoRAParam))(lora, x, y)
    ga = [np.asarray(g) for path, g in jax.tree.leaves_with_path(grads) if path[-2].key == "a"]
    gb = [np.asarray(g) for path, g in jax.tree.leaves_with_path(grads) if path[-2].key == "b"]
    assert len(ga) == len(gb) == 2 + 6 * TINY["depth"]
    assert all(np.all(g == 0) for g in ga)
    assert all(np.abs(g).max() > 0 for g in gb)


def test_optimizer_step_leaves_base_frozen():
    optax = pytest.importorskip("optax")
    _, lora = tiny_pair()
    before = [np.asarray(v) for v in jax.tree.leaves(nnx.state(lora, FROZEN))]
    b_before = [np.asarray(v) for v in jax.tree.leaves(nnx.state(lora, nnx.LoRAParam))]
    opt = nnx.Optimizer(lora, optax.adamw(1e-2), wrt=nnx.LoRAParam)
    grads = nnx.grad(loss, argnums=nnx.DiffState(0, nnx.LoRAParam))(
        lora, images(8, seed=4), jnp.arange(8) % 10)
    opt.update(lora, grads)
    after = [np.asarray(v) for v in jax.tree.leaves(nnx.state(lora, FROZEN))]
    assert all(np.array_equal(u, v) for u, v in zip(before, after))
    b_after = [np.asarray(v) for v in jax.tree.leaves(nnx.state(lora, nnx.LoRAParam))]
    assert any(not np.array_equal(u, v) for u, v in zip(b_before, b_after))
