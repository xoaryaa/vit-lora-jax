"""Tests for vit_lora_jax/train.py.

The most important check is that ``fit`` and ``run_recovery`` reproduce the notebook's
original inline loops bit for bit (same data order, same augmentation keys, same updates).
The reference loops below are copied from notebook cells 7, 8 and 16 as they were before
the move, with only the dataset globals turned into arguments.
"""

import numpy as np
import pytest

pytest.importorskip("flax")
optax = pytest.importorskip("optax")

import jax
import jax.numpy as jnp
from flax import nnx

from vit_lora_jax.lora import FROZEN, attach_lora
from vit_lora_jax.model import ViT, model_from
from vit_lora_jax.train import PAD, accuracy, augment, fit, loss_fn, make_step, run_recovery

TINY = dict(patch=8, dim=12, depth=1, heads=2, mlp_dim=24, num_classes=3, img=32)


def data(n, seed, img=32):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, img, img, 3)).astype(np.float32)
    return jnp.asarray(x), jnp.asarray(rng.integers(0, 3, n).astype(np.int32))


def params_of(model, kind=nnx.Param):
    return jax.tree.map(np.asarray, nnx.to_pure_dict(nnx.state(model, kind)))


def assert_trees_equal(a, b):
    la, lb = jax.tree.leaves(a), jax.tree.leaves(b)
    assert len(la) == len(lb)
    for u, v in zip(la, lb):
        np.testing.assert_array_equal(u, v)


# --- the notebook's original code (cells 7, 8 and 16), for the equivalence tests ---------

def nb_augment(key, x):
    B = x.shape[0]
    k1, k2 = jax.random.split(key)
    flip = jax.random.bernoulli(k1, 0.5, (B, 1, 1, 1))
    x = jnp.where(flip, x[:, :, ::-1, :], x)
    xp = jnp.pad(x, ((0, 0), (4, 4), (4, 4), (0, 0)), mode="reflect")
    offs = jax.random.randint(k2, (B, 2), 0, 9)
    crop = lambda img, o: jax.lax.dynamic_slice(img, (o[0], o[1], 0), (32, 32, 3))
    return jax.vmap(crop)(xp, offs)


@nnx.jit
def nb_train_step(model, optimizer, key, x, y):
    x = nb_augment(key, x)
    loss, grads = nnx.value_and_grad(loss_fn)(model, x, y)
    optimizer.update(model, grads)
    return loss


@nnx.jit
def nb_lora_step(model, optimizer, key, x, y):
    x = nb_augment(key, x)
    grads = nnx.grad(loss_fn, argnums=nnx.DiffState(0, nnx.LoRAParam))(model, x, y)
    optimizer.update(model, grads)


def nb_loop(step, model, optimizer, Xtr, Ytr, epochs, batch, key):
    steps_per_epoch = len(Xtr) // batch
    for epoch in range(epochs):
        key, kp = jax.random.split(key)
        perm = jax.random.permutation(kp, len(Xtr))
        for s in range(steps_per_epoch):
            idx = perm[s * batch:(s + 1) * batch]
            key, ka = jax.random.split(key)
            step(model, optimizer, ka, Xtr[idx], Ytr[idx])


def nb_run_recovery(params, Xtr, Ytr, epochs, batch, lr=1e-3, wd=1e-4, seed=42):
    m = attach_lora(model_from(params, **TINY), seed=seed)
    spe = len(Xtr) // batch
    tx = optax.chain(optax.clip_by_global_norm(1.0),
                     optax.adamw(optax.cosine_decay_schedule(lr, epochs * spe), weight_decay=wd))
    opt = nnx.Optimizer(m, tx, wrt=nnx.LoRAParam)
    nb_loop(nb_lora_step, m, opt, Xtr, Ytr, epochs, batch, jax.random.key(seed))
    return m


# --- equivalence with the notebook ------------------------------------------------------

def test_augment_matches_the_notebook_on_cifar_shapes():
    x, _ = data(16, 0)
    for seed in range(3):
        np.testing.assert_array_equal(augment(jax.random.key(seed), x),
                                      nb_augment(jax.random.key(seed), x))


def test_fit_reproduces_the_notebook_training_loop_exactly():
    x, y = data(100, 1)                  # 100 // 32 = 3 steps per epoch, 4 examples dropped
    tx = lambda: optax.adamw(1e-3, weight_decay=0.05)
    ref = ViT(rngs=nnx.Rngs(0), **TINY)
    nb_loop(nb_train_step, ref, nnx.Optimizer(ref, tx(), wrt=nnx.Param), x, y, 2, 32,
            jax.random.key(0))
    new = ViT(rngs=nnx.Rngs(0), **TINY)
    fit(make_step(), new, nnx.Optimizer(new, tx(), wrt=nnx.Param), x, y, 2, 32,
        jax.random.key(0))
    assert_trees_equal(params_of(new), params_of(ref))


def test_run_recovery_reproduces_the_notebook_lora_run_exactly():
    x, y = data(100, 2)
    params = params_of(ViT(rngs=nnx.Rngs(3), **TINY))
    ref = nb_run_recovery(params, x, y, epochs=2, batch=32)
    result, new = run_recovery(params, (x, y), data(40, 4), "test", epochs=2, batch=32,
                               log=lambda _: None, **TINY)
    assert_trees_equal(params_of(new), params_of(ref))
    assert result["adapters"] == sum(v.size for v in jax.tree.leaves(params_of(new, nnx.LoRAParam)))


# --- augment ----------------------------------------------------------------------------

@pytest.mark.parametrize("img", [16, 32])
def test_every_augmented_image_is_a_crop_of_the_padded_image(img):
    x, _ = data(24, 5, img=img)
    out = np.asarray(augment(jax.random.key(7), x))
    assert out.shape == x.shape
    x = np.asarray(x)
    padded = {f: np.pad(x[:, :, ::-1] if f else x, ((0, 0), (PAD, PAD), (PAD, PAD), (0, 0)),
                        mode="reflect") for f in (False, True)}
    seen = set()
    for b in range(len(x)):
        hits = [(f, i, j) for f in (False, True)
                for i in range(2 * PAD + 1) for j in range(2 * PAD + 1)
                if np.array_equal(out[b], padded[f][b, i:i + img, j:j + img])]
        assert hits, f"image {b} is not a crop of its padded input"
        seen |= {hits[0][0]}
    assert seen == {False, True}          # both flipped and unflipped images occur


def test_augment_depends_only_on_the_key():
    x, _ = data(8, 6)
    a, b = augment(jax.random.key(1), x), augment(jax.random.key(1), x)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, augment(jax.random.key(2), x))


# --- make_step, fit, accuracy -----------------------------------------------------------

def test_lora_step_gives_the_base_weights_no_gradient_and_no_update():
    x, y = data(32, 8)
    model = attach_lora(ViT(rngs=nnx.Rngs(0), **TINY), seed=0)
    before = params_of(model, FROZEN)
    opt = nnx.Optimizer(model, optax.adamw(1e-2, weight_decay=0.1), wrt=nnx.LoRAParam)
    step = make_step(nnx.LoRAParam)
    for k in range(3):
        step(model, opt, jax.random.key(k), x, y)
    assert_trees_equal(params_of(model, FROZEN), before)   # weight decay would move them too
    assert np.abs(params_of(model, nnx.LoRAParam)["head"]["b"]).sum() > 0


def test_step_without_augment_ignores_the_key():
    x, y = data(32, 9)
    out = []
    for k in (0, 1):
        m = ViT(rngs=nnx.Rngs(0), **TINY)
        make_step(augment=None)(m, nnx.Optimizer(m, optax.sgd(0.1), wrt=nnx.Param),
                                jax.random.key(k), x, y)
        out.append(params_of(m))
    assert_trees_equal(*out)


def test_fit_reports_each_epoch_and_rejects_an_oversized_batch():
    x, y = data(40, 10)
    m = ViT(rngs=nnx.Rngs(0), **TINY)
    opt = nnx.Optimizer(m, optax.sgd(0.01), wrt=nnx.Param)
    seen = []
    loss = fit(make_step(), m, opt, x, y, 3, 16, jax.random.key(0),
               on_epoch=lambda e, l, s: seen.append((e, l, s)))
    assert [e for e, _, _ in seen] == [1, 2, 3]
    assert loss == seen[-1][1] and all(s >= 0 for _, _, s in seen)
    with pytest.raises(ValueError, match="larger than"):
        fit(make_step(), m, opt, x, y, 1, 41, jax.random.key(0))


@pytest.mark.parametrize("batch", [1, 7, 30, 1000])
def test_accuracy_counts_every_example_including_a_partial_batch(batch):
    x, y = data(30, 11)
    m = ViT(rngs=nnx.Rngs(0), **TINY)
    expected = float((np.asarray(m(x)).argmax(-1) == np.asarray(y)).mean())
    assert accuracy(m, x, y, batch=batch) == pytest.approx(expected, abs=1e-12)


def test_run_recovery_starts_at_the_loaded_models_accuracy():
    params = params_of(ViT(rngs=nnx.Rngs(5), **TINY))
    test = data(50, 12)
    logs = []
    result, _ = run_recovery(params, data(64, 13), test, "ctl", epochs=1, batch=32,
                             log=logs.append, **TINY)
    assert result["before"] == accuracy(model_from(params, **TINY), *test)
    assert result["label"] == "ctl" and set(result) == {"label", "adapters", "before", "after"}
    assert logs[0].startswith("[ctl] adapters=") and logs[1].startswith("  epoch 1  test acc")
