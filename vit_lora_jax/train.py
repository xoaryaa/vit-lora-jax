"""Training, augmentation, evaluation and LoRA recovery, shared by the notebook and the tests.

The notebook used to define these inline (cells 7, 8 and 16), so the CPU smoke test had to
keep its own copies of the training and LoRA steps, and nothing checked that the two
matched. Now both call this module:

* ``augment``: random horizontal flip, then a random crop of the reflect-padded image
  (pad 4, so 81 offsets), vmapped over the batch. The crop size is read from the input, so
  the same code runs on the 32x32 CIFAR-10 images and on the tests' 16x16 images.
* ``make_step(wrt)``: one jitted AdamW step on the variables selected by ``wrt``:
  ``nnx.Param`` trains the whole ViT, ``nnx.LoRAParam`` only the adapters. The gradient
  is taken with ``nnx.DiffState(0, wrt)``, so the frozen base weights get no gradient at
  all, not just a zero update.
* ``fit``: the notebook's epoch loop. Its random-key schedule is part of the experiment:
  one split per epoch for the permutation, then one split per step for the augmentation,
  and the last partial batch dropped. ``tests/test_train.py`` replays the original inline
  loop and checks that ``fit`` gives bit-identical weights, so a rerun of the notebook
  with this module reproduces the saved runs' data order and augmentations.
* ``accuracy``: batched top-1 accuracy, including a final partial batch (the notebook's
  version silently assumed the test set was a multiple of 1000).
* ``run_recovery``: attach rank-r adapters to a (faulty) param dict, train them with the
  notebook's optimizer chain (global-norm clip 1.0, AdamW with cosine decay), and check that
  the base weights did not change. It returns the trained model instead of storing it in
  the notebook's ``last_lora_model`` global.
"""

import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from .lora import FROZEN, adapter_count, attach_lora
from .model import model_from

PAD = 4


def augment(key, x, pad=PAD):
    """Random horizontal flip and random crop, per image, of a batch (B, H, W, C).

    Each output image is the H x W window at a random offset in [0, 2 * pad] of the
    reflect-padded, possibly flipped input, so the shape is unchanged.
    """
    B, H, W, C = x.shape
    k1, k2 = jax.random.split(key)
    flip = jax.random.bernoulli(k1, 0.5, (B, 1, 1, 1))
    x = jnp.where(flip, x[:, :, ::-1, :], x)
    xp = jnp.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0)), mode="reflect")
    offs = jax.random.randint(k2, (B, 2), 0, 2 * pad + 1)
    crop = lambda img, o: jax.lax.dynamic_slice(img, (o[0], o[1], 0), (H, W, C))
    return jax.vmap(crop)(xp, offs)


def loss_fn(model, x, y):
    """Mean softmax cross-entropy of the model's logits against integer labels."""
    return optax.softmax_cross_entropy_with_integer_labels(model(x), y).mean()


def make_step(wrt=nnx.Param, augment=augment):
    """A jitted ``step(model, optimizer, key, x, y) -> loss`` that trains ``wrt`` only.

    ``augment(key, x)`` is applied to the batch first; pass ``augment=None`` to train on
    the batch as given (``key`` is then unused). The optimizer must be built with the
    same ``wrt``.
    """
    @nnx.jit
    def step(model, optimizer, key, x, y):
        if augment is not None:
            x = augment(key, x)
        loss, grads = nnx.value_and_grad(loss_fn, argnums=nnx.DiffState(0, wrt))(model, x, y)
        optimizer.update(model, grads)
        return loss
    return step


def fit(step, model, optimizer, x, y, epochs, batch, key, on_epoch=None):
    """Train for ``epochs`` passes over (x, y) with ``step``; return the last batch's loss.

    Each epoch draws a fresh permutation and runs ``len(x) // batch`` steps (the last
    partial batch is dropped), with a fresh augmentation key per step, in the order the
    notebook used. ``on_epoch(epoch, loss, seconds)`` is called after each epoch, with the
    epoch counted from 1 and the wall time of its training steps.
    """
    x, y = jnp.asarray(x), jnp.asarray(y)
    steps = len(x) // batch
    if steps == 0:
        raise ValueError(f"batch {batch} is larger than the {len(x)} training examples")
    loss = None
    for epoch in range(epochs):
        t0 = time.perf_counter()
        key, kp = jax.random.split(key)
        perm = jax.random.permutation(kp, len(x))
        for s in range(steps):
            idx = perm[s * batch:(s + 1) * batch]
            key, ka = jax.random.split(key)
            loss = step(model, optimizer, ka, x[idx], y[idx])
        loss = float(loss)                      # waits for the last step to finish
        if on_epoch is not None:
            on_epoch(epoch + 1, loss, time.perf_counter() - t0)
    return loss


@nnx.jit
def _correct(model, x, y):
    return (model(x).argmax(-1) == y).sum()


def accuracy(model, x, y, batch=1000):
    """Top-1 accuracy of ``model`` on (x, y), evaluated ``batch`` examples at a time."""
    x, y = jnp.asarray(x), jnp.asarray(y)
    correct = sum(int(_correct(model, x[i:i + batch], y[i:i + batch]))
                  for i in range(0, len(x), batch))
    return correct / len(x)


def run_recovery(params, train, test, label, *, epochs=5, batch=128, lr=1e-3, wd=1e-4,
                 seed=42, rank=4, alpha=4.0, augment=augment, log=print, **config):
    """Train LoRA adapters on a ViT loaded from ``params``; return (result, model).

    ``params`` is a plain ViT param dict, usually ``clustering.decode`` of a faulty
    encoding; ``train`` and ``test`` are (x, y) pairs; ``config`` is passed to
    ``model_from``. The defaults are the notebook's (and the lab's ResNet-18 run's).
    ``result`` has the keys of ``results/lora_results.json``: label, adapters, and the
    test accuracy before and after training. Raises ``RuntimeError`` if training changed
    any base weight.
    """
    model = attach_lora(model_from(params, **config), rank=rank, alpha=alpha, seed=seed)
    n_adapter = adapter_count(model)
    before = accuracy(model, *test)             # B = 0, so this is the faulty accuracy
    snap = [np.asarray(v) for v in jax.tree.leaves(nnx.state(model, FROZEN))]

    steps = len(train[0]) // batch
    tx = optax.chain(optax.clip_by_global_norm(1.0),
                     optax.adamw(optax.cosine_decay_schedule(lr, epochs * steps),
                                 weight_decay=wd))
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.LoRAParam)
    log(f"[{label}] adapters={n_adapter}  before={before:.4f}")
    fit(make_step(nnx.LoRAParam, augment), model, optimizer, *train, epochs, batch,
        jax.random.key(seed),
        on_epoch=lambda ep, _loss, _sec: log(f"  epoch {ep}  test acc {accuracy(model, *test):.4f}"))

    after = [np.asarray(v) for v in jax.tree.leaves(nnx.state(model, FROZEN))]
    if not all(np.array_equal(a, b) for a, b in zip(snap, after)):
        raise RuntimeError("LoRA training changed the base weights")
    result = {"label": label, "adapters": int(n_adapter), "before": before,
              "after": accuracy(model, *test)}
    return result, model
