"""Does LoRA repair the faulty weights? Trained adapters vs. the best possible rank-r repair.

    python -m vit_lora_jax.repair            # about 5 minutes on 2 CPU cores, no download

Let D = W_stored - W be the noise that clustering and faults leave in a kernel (d_in, d_out).
An adapter that repairs it needs A B = -D, but D is close to random and so has full rank. Two
rank-r adapters are optimal in closed form (Eckart-Young), for two meanings of "repair":

* nearest weights: minimise ||D + A B||^2. Keep the top r right singular vectors V of D and
  set A = -D V, B = V^T. For independent noise the largest singular values are close to
  s (sqrt(d_in) + sqrt(d_out)), the Marchenko-Pastur edge, so the best rank-r adapter removes
  only about r (sqrt(d_in) + sqrt(d_out))^2 / (d_in d_out) of the energy: 8% for a 192x192
  layer at rank 4. (It is an overestimate, slight at rank 4: only the first singular value is
  at the edge.)
* nearest outputs: minimise ||X D + X A B||^2 for the inputs X the layer really sees. The
  solution has the same form, with V taken from X D instead of D. If X mostly lies in a few
  directions, a low-rank adapter only has to fix D along those. It needs the second moment
  X^T X / n from unlabelled data and no gradients.

``main`` compares both with LoRA trained as in the notebook, at the same rank and on the same
faulty weights. Trained LoRA sees labels and optimises the loss of the whole network; the
closed-form adapters fix each layer separately and never see the loss.

The model has the layer sizes of the CIFAR-10 ViT (width 192, MLP 384) but 2 blocks and 8x8
scikit-learn digits, so that it runs on a CPU. It shows a mechanism; its accuracies say
nothing about the CIFAR-10 model.
"""

import numpy as np

from .clustering import cluster_tensor, decode, encode_params, get, kernel_paths
from .faults import apply_pattern, generate_fault_pattern

CONFIG = dict(patch=2, dim=192, depth=2, heads=3, mlp_dim=384, num_classes=10, img=8)


def random_noise_ceiling(d_in, d_out, rank):
    """Approximate share of i.i.d. noise energy that the best rank-r adapter can remove."""
    return min(1.0, rank * (np.sqrt(d_in) + np.sqrt(d_out)) ** 2 / (d_in * d_out))


def energy(d, moment=None):
    """||d||^2, or E||x d||^2 over inputs with second moment ``moment`` = E[x^T x]."""
    d = np.asarray(d, dtype=np.float64)
    return np.sum(d * (d if moment is None else moment @ d))


def best_adapter(noise, rank, moment=None):
    """The rank-r (A, B) that minimises ``energy(noise + A @ B, moment)``.

    Without ``moment`` this is the closest repair of the weights; with it, of the outputs.
    """
    d = np.asarray(noise, dtype=np.float64)
    gram = d.T @ (d if moment is None else moment @ d)
    v = np.linalg.eigh(gram)[1][:, -rank:]          # eigenvalues are in ascending order
    return -(d @ v), v.T


def repair(clean, stored, rank, moments=None):
    """``stored`` with ``best_adapter`` folded into every kernel (a new param dict)."""
    out = decode(stored, {})                        # plain copy
    for path in kernel_paths(clean):
        noise = get(stored, path) - get(clean, path)
        a, b = best_adapter(noise, rank, None if moments is None else moments[path])
        get(out, path[:-1])["kernel"] = (get(stored, path) + a @ b).astype(np.float32)
    return out


def noise_left(clean, stored, repaired, moments):
    """(weight noise left, output error left, adapter energy), as fractions of the noise.

    The weight noise and the adapter energy are summed over all kernels. The output error is
    averaged over layers, because layer outputs have different scales.
    """
    before, after, adapter, output = 0.0, 0.0, 0.0, []
    for path, moment in moments.items():
        w, w_stored, w_rep = (np.asarray(get(p, path), dtype=np.float64)
                              for p in (clean, stored, repaired))
        before += energy(w_stored - w)
        after += energy(w_rep - w)
        adapter += energy(w_rep - w_stored)
        output.append(energy(w_rep - w, moment) / energy(w_stored - w, moment))
    return after / before, np.mean(output), adapter / before


def input_moments(params, x, **config):
    """{kernel path: E[x^T x]} of every Linear's input when the ViT runs on images ``x``."""
    from flax import nnx

    from .model import model_from

    moments = {}

    class Recorder(nnx.Module):
        def __init__(self, layer, path):
            self.layer, self.path = layer, path

        def __call__(self, h):
            rows = np.asarray(h, dtype=np.float64).reshape(-1, h.shape[-1])
            moments[self.path] = rows.T @ rows / len(rows)
            return self.layer(h)

    model = model_from(params, **config)
    for path in list(kernel_paths(params)):
        parent = model
        for key in path[:-2]:
            parent = parent[key] if isinstance(key, int) else getattr(parent, key)
        setattr(parent, path[-2], Recorder(getattr(parent, path[-2]), path))
    model(x)                                        # not jitted, so the recorder sees arrays
    return moments


def _ceiling_table():
    print("Largest share of K=16, p=50% fault noise that rank-r adapters can remove (normal weights)")
    print(f"  {'layer':<10}{'rank 4':>8}{'formula':>9}{'rank 16':>9}{'formula':>9}{'rank to remove half':>21}")
    rng = np.random.default_rng(0)
    for shape in ((192, 192), (192, 384)):
        cb, idx = cluster_tensor(rng.normal(size=shape))
        enc = {"w": (cb, idx)}
        noise = cb[apply_pattern(enc, generate_fault_pattern(enc, 0.5, 132))["w"]] - cb[idx]
        s2 = np.linalg.svd(noise, compute_uv=False) ** 2
        share = np.cumsum(s2) / np.sum(s2)
        cells = "".join(f"{share[r - 1]:>{n}.1%}{random_noise_ceiling(*shape, r):>9.1%}"
                        for r, n in ((4, 8), (16, 9)))
        print(f"  {'x'.join(map(str, shape)):<10}{cells}{np.searchsorted(share, 0.5) + 1:>21}")


def digits():
    """8x8 scikit-learn digits as RGB in [-1, 1]: (x_train, y_train, x_test, y_test).

    One fixed shuffle, then 1,300 training and 497 test images.
    """
    import jax.numpy as jnp
    from sklearn.datasets import load_digits

    data = load_digits()
    order = np.random.default_rng(0).permutation(len(data.target))
    images = np.repeat((data.images[order] / 8 - 1)[..., None], 3, axis=-1).astype(np.float32)
    x, y = jnp.asarray(images), jnp.asarray(data.target[order])
    return x[:1300], y[:1300], x[1300:], y[1300:]


def fit(model, tx, kind, steps, seed, x, y, batch=64):
    """Train the ``kind`` variables of ``model`` (in place) on random batches of (x, y)."""
    import optax
    from flax import nnx

    def loss_fn(model, xb, yb):
        return optax.softmax_cross_entropy_with_integer_labels(model(xb), yb).mean()

    @nnx.jit
    def step(model, opt, xb, yb):
        opt.update(model, nnx.grad(loss_fn, argnums=nnx.DiffState(0, kind))(model, xb, yb))
    opt, rng = nnx.Optimizer(model, tx, wrt=kind), np.random.default_rng(seed)
    for _ in range(steps):
        i = rng.choice(len(x), batch, replace=False)
        step(model, opt, x[i], y[i])
    return model


def train_clean(x, y, seed, steps=1500):
    """Train the small digits ViT from scratch; returns its pure param dict (NumPy)."""
    import jax
    import optax
    from flax import nnx

    from .model import ViT

    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(
        optax.warmup_cosine_decay_schedule(0, 1e-3, steps // 10, steps), weight_decay=0.05))
    model = fit(ViT(rngs=nnx.Rngs(seed), **CONFIG), tx, nnx.Param, steps, seed, x, y)
    return jax.tree.map(np.asarray, nnx.to_pure_dict(nnx.state(model, nnx.Param)))


def main():
    import optax
    from flax import nnx

    from .lora import attach_lora, fold
    from .model import model_from

    _ceiling_table()

    x_tr, y_tr, x_te, y_te = digits()

    def accuracy(params):
        return float((model_from(params, **CONFIG)(x_te).argmax(-1) == y_te).mean())

    def train_lora(params, steps=300):              # the notebook's optimizer, fewer steps
        tx = optax.chain(optax.clip_by_global_norm(1.0),
                         optax.adamw(optax.cosine_decay_schedule(1e-3, steps), weight_decay=1e-4))
        model = attach_lora(model_from(params, **CONFIG), rank=4, alpha=4.0, seed=42)
        return fold(fit(model, tx, nnx.LoRAParam, steps, 1, x_tr, y_tr))

    controls, rows, top4 = {}, {}, []
    for train_seed in range(3):
        clean = train_clean(x_tr, y_tr, train_seed)
        moments = input_moments(clean, x_tr, **CONFIG)
        top4 += [np.linalg.eigvalsh(m)[-4:].sum() / np.trace(m) for m in moments.values()]
        enc = encode_params(clean, k=4)
        for name, params in (("clean FP32", clean), ("clean + trained LoRA", train_lora(clean)),
                             ("K=4, no faults", decode(clean, enc))):
            controls.setdefault(name, []).append(accuracy(params))
        for seed in (132, 133):
            pattern = generate_fault_pattern(enc, 0.5, seed)
            stored = decode(clean, enc, apply_pattern(enc, pattern))
            for name, params in (("no adapter", stored),
                                 ("nearest weights", repair(clean, stored, 4)),
                                 ("nearest outputs", repair(clean, stored, 4, moments)),
                                 ("trained LoRA", train_lora(stored))):
                rows.setdefault(name, []).append(
                    (accuracy(params), *noise_left(clean, stored, params, moments)))
        # The codebook size used for CIFAR-10, to show why it is not used here.
        enc = encode_params(clean, k=16)
        pattern = generate_fault_pattern(enc, 0.5, 132)
        controls.setdefault("K=16, no faults", []).append(accuracy(decode(clean, enc)))
        controls.setdefault("K=16, p=50%", []).append(
            accuracy(decode(clean, enc, apply_pattern(enc, pattern))))

    def span(values):
        return f"{np.mean(values):.1%} [{min(values):.1%}, {max(values):.1%}]"

    print(f"\nTwo-block ViT on 8x8 digits, {len(x_te)} test images: mean [min, max] over 3 models")
    print(f"  top 4 directions hold {min(top4):.0%}-{max(top4):.0%} of each layer's input energy")
    for name, acc in controls.items():
        print(f"  {name:<22}{span(acc)}")
    print("\nRank-4 adapters at K=4, p=50%, 3 models x 2 fault patterns")
    print(f"  {'adapter':<18}{'accuracy [min, max]':>24}{'weight noise left':>19}"
          f"{'output error left':>19}{'adapter energy':>16}")
    for name, vals in rows.items():
        _, weight, output, size = np.mean(vals, axis=0)
        print(f"  {name:<18}{span([v[0] for v in vals]):>24}{weight:>19.1%}{output:>19.1%}"
              f"{size:>16.1%}")


if __name__ == "__main__":
    main()
