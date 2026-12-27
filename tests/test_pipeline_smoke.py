"""End-to-end CPU smoke test: the whole notebook pipeline on a tiny ViT, in seconds.

train -> cluster (K-means codebooks) -> inject a static fault pattern -> LoRA recovery
-> fold, on a synthetic 16x16 task. The unit tests check each stage alone; this test
checks that the stages fit together, using the notebook's own training loop and
``run_recovery`` from ``vit_lora_jax/train.py`` (same loss, same optimizer chain for LoRA,
same ``wrt=nnx.LoRAParam`` / ``DiffState`` split), and pins the invariants the reported
results depend on:

* fresh adapters leave the faulty model's predictions bit-for-bit unchanged, so the
  "before LoRA" accuracy really is the faulty accuracy;
* after LoRA training every frozen kernel is still exactly the decoded faulty weights,
  so each value is still one of its matrix's codebook entries and the stored 4-bit cells
  never have to be rewritten (the adapters live in a separate branch);
* LoRA lowers the faulty model's loss on held-out data;
* folding the trained adapters reproduces the unmerged model's logits.

The task: Gaussian-noise images with one brightened quadrant; the label is the quadrant.
Global average pooling throws away token positions, so the model can only solve it by
using the positional embedding through attention and the MLPs, which exercises every
part of the ViT. Thresholds are loose and every source of randomness is seeded.
"""

import numpy as np
import pytest

pytest.importorskip("flax")
optax = pytest.importorskip("optax")

import jax
import jax.numpy as jnp
from flax import nnx

from vit_lora_jax.clustering import decode, encode_params, get
from vit_lora_jax.faults import apply_pattern, count_faulted, generate_fault_pattern
from vit_lora_jax.lora import FROZEN, attach_lora, fold
from vit_lora_jax.model import ViT, model_from
from vit_lora_jax.train import accuracy, fit, loss_fn, make_step, run_recovery

TINY = dict(patch=4, dim=24, depth=2, heads=3, mlp_dim=48, num_classes=4, img=16)
K = 4             # coarse codebooks and a high fault rate, so the faults visibly hurt
FAULT_RATE = 0.5


def quadrant_task(n, seed):
    """Images (n, 16, 16, 3) with quadrant ``y`` brightened by +1.5; labels y in 0..3."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 4, n)
    x = rng.normal(size=(n, 16, 16, 3)).astype(np.float32)
    for i, q in enumerate(y):
        r, c = divmod(int(q), 2)
        x[i, 8 * r:8 * r + 8, 8 * c:8 * c + 8] += 1.5
    return jnp.asarray(x), jnp.asarray(y)


@nnx.jit
def evaluate(model, x, y):
    return loss_fn(model, x, y), (model(x).argmax(-1) == y).mean()


@pytest.fixture(scope="module")
def pipeline():
    x_tr, y_tr = quadrant_task(2048, seed=0)
    x_te, y_te = quadrant_task(512, seed=1)

    # 1. Train the FP32 base model.
    model = ViT(rngs=nnx.Rngs(0), **TINY)
    init_loss, _ = evaluate(model, x_te, y_te)
    # No augmentation: a horizontal flip would move the bright quadrant and change the label.
    fit(make_step(augment=None), model, nnx.Optimizer(model, optax.adamw(3e-3), wrt=nnx.Param),
        x_tr, y_tr, epochs=5, batch=64, key=jax.random.key(0))
    params = jax.tree.map(np.asarray, nnx.to_pure_dict(nnx.state(model, nnx.Param)))

    # 2. Cluster every kernel, 3. fault the stored indices, decode to FP32 weights.
    encoding = encode_params(params, k=K)
    pattern = generate_fault_pattern(encoding, FAULT_RATE, seed=132)
    faulty_params = decode(params, encoding, apply_pattern(encoding, pattern))
    faulty = model_from(faulty_params, **TINY)

    # 4. LoRA recovery: the notebook's run_recovery, with a higher learning rate.
    fresh = attach_lora(model_from(faulty_params, **TINY), rank=4, alpha=4.0, seed=42)
    before = np.asarray(fresh(x_te))
    result, lora = run_recovery(faulty_params, (x_tr, y_tr), (x_te, y_te), "smoke",
                                epochs=5, batch=64, lr=3e-3, augment=None,
                                log=lambda _: None, **TINY)

    return dict(test=(x_te, y_te), init_loss=float(init_loss), model=model,
                clustered=model_from(decode(params, encoding), **TINY), encoding=encoding,
                pattern=pattern, faulty_params=faulty_params, faulty=faulty,
                before=before, result=result, lora=lora)


def test_base_model_learns(pipeline):
    loss, acc = evaluate(pipeline["model"], *pipeline["test"])
    assert float(loss) < 0.5 * pipeline["init_loss"]
    assert float(acc) > 0.9


def test_faults_hit_about_p_of_the_cells(pipeline):
    n_cells = sum(idx.size for _, idx in pipeline["encoding"].values())
    assert abs(count_faulted(pipeline["pattern"]) / n_cells - FAULT_RATE) < 0.05


def test_faults_hurt_and_lora_recovers(pipeline):
    test = pipeline["test"]
    clustered_loss, _ = evaluate(pipeline["clustered"], *test)
    faulty_loss, _ = evaluate(pipeline["faulty"], *test)
    lora_loss, lora_acc = evaluate(pipeline["lora"], *test)
    assert float(faulty_loss) > float(clustered_loss)       # the faults do damage
    # LoRA must close most of the gap the faults opened, not just nudge the loss.
    assert float(lora_loss) < float(faulty_loss) - 0.5 * (float(faulty_loss) - float(clustered_loss))
    assert float(lora_acc) > 0.9


def test_fresh_adapters_reproduce_the_faulty_model(pipeline):
    x_te, _ = pipeline["test"]
    np.testing.assert_array_equal(pipeline["before"], np.asarray(pipeline["faulty"](x_te)))
    # so the "before" accuracy run_recovery reports is the faulty model's accuracy
    assert pipeline["result"]["before"] == accuracy(pipeline["faulty"], *pipeline["test"])
    assert pipeline["result"]["after"] == accuracy(pipeline["lora"], *pipeline["test"])


def test_stored_cells_are_never_rewritten(pipeline):
    # The base state after LoRA training must be exactly the decoded faulty weights, so every
    # clustered kernel still holds only its own codebook values: the 4-bit cells are untouched.
    trained = jax.tree.map(np.asarray, nnx.to_pure_dict(nnx.state(pipeline["lora"], FROZEN)))
    for path, (codebook, _) in pipeline["encoding"].items():
        kernel = get(trained, path[:-1] + ("base", "kernel"))
        np.testing.assert_array_equal(kernel, get(pipeline["faulty_params"], path))
        assert np.isin(kernel, codebook).all()


def test_fold_matches_trained_unmerged(pipeline):
    x_te, _ = pipeline["test"]
    lora = pipeline["lora"]
    np.testing.assert_allclose(np.asarray(model_from(fold(lora), **TINY)(x_te)),
                               np.asarray(lora(x_te)), rtol=1e-4, atol=1e-4)
