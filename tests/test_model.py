import numpy as np
import pytest

pytest.importorskip("flax")

import jax
import jax.numpy as jnp
from flax import nnx

from vit_lora_jax.clustering import get, kernel_paths
from vit_lora_jax.model import ViT, model_from, param_count, patchify

TINY = dict(patch=4, dim=24, depth=2, heads=3, mlp_dim=48, num_classes=10, img=16)


def pure_params(model):
    return jax.tree.map(np.asarray, nnx.to_pure_dict(nnx.state(model, nnx.Param)))


def test_default_config_sizes():
    # Shapes only: these counts follow from the architecture, not from training.
    m = ViT(rngs=nnx.Rngs(0))
    assert param_count(m) == 1_806_154
    params = pure_params(m)
    paths = list(kernel_paths(params))
    assert len(paths) == 38                       # embed + 6 blocks x (q, k, v, o, fc1, fc2) + head
    assert sum(get(params, p).size for p in paths) == 1_780_608


def test_patchify_matches_manual_loop():
    x = np.random.default_rng(0).normal(size=(2, 8, 12, 3)).astype(np.float32)
    out = np.asarray(patchify(jnp.asarray(x), 4))
    assert out.shape == (2, 2 * 3, 4 * 4 * 3)
    for i in range(2):
        for j in range(3):
            patch = x[:, 4 * i:4 * i + 4, 4 * j:4 * j + 4, :].reshape(2, -1)
            np.testing.assert_array_equal(out[:, i * 3 + j], patch)


def test_forward_shape_and_finite():
    m = ViT(rngs=nnx.Rngs(0), **TINY)
    x = jnp.asarray(np.random.default_rng(1).normal(size=(5, 16, 16, 3)), dtype=jnp.float32)
    y = m(x)
    assert y.shape == (5, 10)
    assert np.all(np.isfinite(np.asarray(y)))


def test_model_from_round_trip():
    src = ViT(rngs=nnx.Rngs(7), **TINY)
    dst = model_from(pure_params(src), **TINY)    # built from Rngs(0), then overwritten
    x = jnp.asarray(np.random.default_rng(2).normal(size=(3, 16, 16, 3)), dtype=jnp.float32)
    np.testing.assert_allclose(np.asarray(dst(x)), np.asarray(src(x)), rtol=1e-6, atol=1e-6)


def test_model_from_uses_given_weights():
    m = ViT(rngs=nnx.Rngs(0), **TINY)
    params = pure_params(m)
    params["head"]["kernel"] = np.zeros_like(params["head"]["kernel"])
    params["head"]["bias"] = np.arange(10, dtype=np.float32)
    out = model_from(params, **TINY)(jnp.ones((2, 16, 16, 3)))
    np.testing.assert_allclose(np.asarray(out), np.tile(np.arange(10.0), (2, 1)), atol=1e-6)


def test_attention_heads_are_independent():
    # Output of a head must not depend on other heads' query/key/value channels.
    m = ViT(rngs=nnx.Rngs(0), **TINY)
    attn = m.blocks[0].attn
    x = jnp.asarray(np.random.default_rng(3).normal(size=(1, 16, 24)), dtype=jnp.float32)
    d = 24 // 3

    def head0_out(attn):
        # Apply attention up to (but not including) the output projection, keep head 0.
        q, k, v = attn.q(x), attn.k(x), attn.v(x)
        q0, k0, v0 = q[..., :d], k[..., :d], v[..., :d]
        att = jax.nn.softmax(q0 @ k0.transpose(0, 2, 1) / jnp.sqrt(d), axis=-1)
        return att @ v0

    ref = np.asarray(head0_out(attn))
    # Zero out o's rows for heads 1 and 2: the module output then depends only on head 0.
    w = np.asarray(attn.o.kernel[...]).copy()
    w[d:] = 0.0
    attn.o.kernel[...] = jnp.asarray(w)
    got = np.asarray(attn(x)) - np.asarray(attn.o.bias[...])
    np.testing.assert_allclose(got, ref @ w[:d], rtol=1e-5, atol=1e-5)


def test_rejects_bad_config():
    with pytest.raises(ValueError):
        ViT(rngs=nnx.Rngs(0), patch=5)
    with pytest.raises(ValueError):
        ViT(rngs=nnx.Rngs(0), dim=190, heads=3)
