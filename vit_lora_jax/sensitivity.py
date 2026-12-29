"""Which faults hurt: fault noise weighted by the curvature of the model's predictions.

    python -m vit_lora_jax.sensitivity       # about 8 minutes on 2 CPU cores, no download

``perturb.py`` measures fault noise as its energy ||d||^2, which counts every weight alike.
The network does not. Let p(y | x, w) be the clustered model's predictions and w + d the
faulty weights. To second order, the change in predictions is

    E_x KL(p(. | x, w) || p(. | x, w + d))  ~  1/2 d^T F d,

where F = E_x sum_y p(y|x) g_y g_y^T, with g_y the gradient of log p(y | x, w), is the Fisher
information. Unlike a Taylor expansion of the loss, this has no first-order term (the KL is
smallest at d = 0) and needs no labels, only unlabelled inputs. Faults in different cells are
independent, so the cross terms of E[d^T F d] are products of two means, each O(p), and

    E[KL]  ~  1/2 sum_i F_ii E[d_i^2]  =  p/2 sum_i F_ii s_i,

with s_i the squared jump of a faulted cell, averaged over its two directions. It depends only
on the cell's level (``perturb.level_fault_energy``). So the expected damage of every cell is
known before any fault is drawn: the diagonal of F, which costs one backward pass per class per
input, times a number per level. Summed over a layer it says which layers are sensitive; sorted
over cells it says which cells to keep in reliable storage.

``main`` checks this on the two-block digits ViT of ``repair.py`` with K=16 codebooks, against
measured KL with faults in one type of layer at a time, and compares protecting cells chosen by
fault energy alone (the outer levels of each codebook, as in ``levels.py``) with cells chosen by
F_ii s_i. The Fisher comes from 250 held-out images and the KL is measured on 247 others.
"""

import numpy as np

from .clustering import decode, encode_params, get
from .faults import apply_pattern, generate_fault_pattern
from .perturb import level_fault_energy
from .repair import CONFIG, digits, train_clean


def cell_moments(codebook, indices):
    """(E[d], E[d^2]) of each cell's jump if it is faulted, under the model in ``faults.py``.

    Multiply by p for the unconditional moments. An inner cell moves up or down one gap with
    equal probability, and a cell at the lowest or highest level moves one gap inward.
    """
    gaps = np.diff(np.asarray(codebook, dtype=np.float64))
    mean = np.concatenate([gaps[:1], (gaps[1:] - gaps[:-1]) / 2, -gaps[-1:]])
    return mean[indices], level_fault_energy(codebook)[indices]


def logits_fn(params, **config):
    """A pure function ``(param dict, images) -> logits`` for dicts shaped like ``params``."""
    import jax
    from flax import nnx

    from .model import model_from

    graphdef, state, rest = nnx.split(model_from(params, **config), nnx.Param, ...)

    def logits(pure, x):
        st = jax.tree.map(lambda a: a, state)          # replace_by_pure_dict works in place
        nnx.replace_by_pure_dict(st, pure)
        return nnx.merge(graphdef, st, rest)(x)
    return logits


def fisher_diag(logits, params, x, batch=10):
    """Diagonal of the Fisher information E_x sum_y p(y|x) g_y^2, as a dict like ``params``.

    ``logits(params, x)`` must map a batch of inputs to logits. The sum over y is exact: one
    vector-Jacobian product per class, not a sampled label.
    """
    import jax
    import jax.numpy as jnp

    def one(xi):
        log_p, vjp = jax.vjp(lambda w: jax.nn.log_softmax(logits(w, xi[None])[0]), params)
        grads = jax.vmap(vjp)(jnp.eye(log_p.shape[0]))[0]     # g_y for every class y
        return jax.tree.map(lambda g: jnp.tensordot(jnp.exp(log_p), g ** 2, 1), grads)

    summed = jax.jit(lambda xb: jax.tree.map(lambda a: a.sum(0), jax.vmap(one)(xb)))
    total = None
    for i in range(0, len(x), batch):
        part = summed(x[i:i + batch])
        total = part if total is None else jax.tree.map(jnp.add, total, part)
    return jax.tree.map(lambda a: np.asarray(a, dtype=np.float64) / len(x), total)


def cell_scores(encoding, fisher=None):
    """{path: expected cost of each cell per unit p}: F_ii s_i / 2, or s_i without ``fisher``.

    Summed over a matrix and multiplied by p, the Fisher version is its predicted KL, and the
    other its expected fault energy (as in ``perturb.perturbation``, before normalising).
    """
    scores = {}
    for path, (cb, idx) in encoding.items():
        s = cell_moments(cb, idx)[1]
        scores[path] = s if fisher is None else 0.5 * np.asarray(get(fisher, path)) * s
    return scores


def protect(pattern, scores, fraction):
    """A copy of ``pattern`` without faults in the ``fraction`` of cells with the top scores.

    Cells are ranked over all matrices together, in sorted path order, and ties keep that
    order, so the result is deterministic.
    """
    paths = sorted(scores, key=str)
    flat = np.concatenate([np.ravel(scores[p]) for p in paths])
    safe = np.zeros(flat.size, dtype=bool)
    safe[np.argsort(-flat, kind="stable")[:int(round(fraction * flat.size))]] = True
    out, start = {}, 0
    for path in paths:
        n = np.size(scores[path])
        pos, after = pattern[path]
        keep = ~safe[start:start + n][pos]
        out[path], start = (pos[keep], after[keep]), start + n
    return out


def kl_and_flips(logits, params, faulty, x):
    """(mean KL from ``params``'s predictions to ``faulty``'s, share of changed top-1 labels)."""
    import jax

    log_p, log_q = (jax.nn.log_softmax(logits(w, x)) for w in (params, faulty))
    kl = np.sum(np.exp(log_p) * (log_p - log_q), axis=-1)
    return float(np.mean(kl)), float(np.mean(log_p.argmax(-1) != log_q.argmax(-1)))


def layer_type(path):
    """'embed', 'q', 'k', 'v', 'o', 'fc1', 'fc2' or 'head' for a kernel path."""
    return path[-2] if path[0] == "blocks" else path[0]


GROUPS = ("embed", "q", "k", "v", "o", "fc1", "fc2", "head")


def main(models=3, patterns=5, p=0.1):
    import jax

    x_tr, y_tr, x_te, _ = digits()
    x_cal, x_ev = x_te[:250], x_te[250:]
    rates, fractions = (0.01, 0.1, 0.5), (0.0039, 0.01, 0.05)
    by_group, by_rate, protected, memorised = {}, {}, {}, []

    for train_seed in range(models):
        clean = train_clean(x_tr, y_tr, train_seed)
        enc = encode_params(clean, k=16)
        base = decode(clean, enc)
        logits = jax.jit(logits_fn(base, **CONFIG))
        fisher = fisher_diag(logits, base, x_cal)
        energy, damage = cell_scores(enc), cell_scores(enc, fisher)
        same = cell_scores(enc, fisher_diag(logits, base, x_ev))
        memorised.append(sum(np.sum(v) for v in cell_scores(
            enc, fisher_diag(logits, base, x_tr[:250])).values()) / sum(
            np.sum(v) for v in damage.values()))

        def measure(sub, rate, seed, keep=None):
            pattern = generate_fault_pattern(sub, rate, seed)
            if keep is not None:
                pattern = protect(pattern, *keep)
            return kl_and_flips(logits, base, decode(base, sub, apply_pattern(sub, pattern)), x_ev)

        for rate in rates:
            pred = [rate * sum(np.sum(v) for v in d.values()) for d in (damage, same)]
            meas = [measure(enc, rate, 1000 + s)[0] for s in range(patterns)]
            by_rate.setdefault(rate, []).append((*pred, np.mean(meas)))

        for group in GROUPS:
            sub = {q: enc[q] for q in enc if layer_type(q) == group}
            meas = [measure(sub, p, 1000 + s)[0] for s in range(patterns)]
            by_group.setdefault(group, []).append((
                sum(idx.size for _, idx in sub.values()), sum(np.sum(energy[q]) for q in sub),
                p * sum(np.sum(damage[q]) for q in sub), np.mean(meas)))

        base_kl = [measure(enc, p, 1000 + s) for s in range(patterns)]
        embed_only = {q: np.full(enc[q][1].shape, float(layer_type(q) == "embed")) for q in enc}
        options = [("patch embedding, whole", embed_only, None)]
        options += [(name, scores, f) for f in fractions
                    for name, scores in (("fault energy", energy), ("Fisher x energy", damage))]
        for name, scores, f in options:
            share = f if f is not None else np.mean(np.concatenate(
                [np.ravel(v) for v in embed_only.values()]))
            res = [measure(enc, p, 1000 + s, (scores, share)) for s in range(patterns)]
            every = {q: (np.arange(np.size(v)), np.zeros(np.size(v), np.uint8))
                     for q, v in scores.items()}
            left = protect(every, scores, share)            # the cells that were not chosen
            chosen = {q: len(every[q][0]) - len(left[q][0]) for q in every}
            in_embed = sum(n for q, n in chosen.items() if layer_type(q) == "embed") / sum(
                chosen.values())
            protected.setdefault((name, f), []).append(
                (share, np.mean([r[0] for r in res]) / np.mean([b[0] for b in base_kl]),
                 np.mean([r[1] for r in res]), in_embed, np.mean([b[1] for b in base_kl])))

    print(f"Two-block digits ViT, K=16, mean over {models} models x {patterns} fault patterns")
    print(f"Fisher from 250 held-out images, KL measured on {len(x_ev)} others\n")
    print("All layers faulted: predicted vs. measured KL (nats)")
    print(f"  {'rate':<10}{'predicted':>10}{'measured':>10}{'ratio':>7}"
          f"   ratio with the Fisher from the evaluation images")
    for rate, v in by_rate.items():
        pred, pred_same, meas = np.mean(v, axis=0)
        print(f"  p = {rate:<6}{pred:>10.2e}{meas:>10.2e}{meas / pred:>7.2f}{meas / pred_same:>9.2f}")

    print(f"\nOne type of layer faulted at p = {p:.0%}")
    print(f"  {'layers':<8}{'cells':>8}{'fault noise':>13}{'predicted KL':>14}"
          f"{'pred. KL':>11}{'meas. KL':>11}{'per unit noise':>16}")
    v = {g: np.mean(by_group[g], axis=0) for g in GROUPS}
    cells, noise, pred = (sum(v[g][i] for g in GROUPS) for i in range(3))
    ref = v["fc1"][2] / v["fc1"][1]
    for g in GROUPS:
        c, e, pr, me = v[g]
        print(f"  {g:<8}{c / cells:>8.2%}{e / noise:>13.1%}{pr / pred:>14.1%}"
              f"{pr:>11.2e}{me:>11.2e}{pr / e / ref:>15.0f}x")
    print(f"  sum of one-type KLs: predicted {pred:.2e}, measured "
          f"{sum(v[g][3] for g in GROUPS):.2e}")

    print(f"\nProtecting cells at p = {p:.0%} (KL left, as a share of no protection)")
    print(f"  {'cells chosen by':<24}{'cells':>8}{'KL left':>10}{'labels changed':>16}"
          f"{'of them in embed':>18}")
    flips = np.mean([b[4] for v in protected.values() for b in v])
    print(f"  {'nothing':<24}{0:>8.2%}{1:>10.0%}{flips:>16.2%}")
    for (name, _), vals in protected.items():
        share, kl_left, fl, embed, _ = np.mean(vals, axis=0)
        print(f"  {name:<24}{share:>8.2%}{kl_left:>10.0%}{fl:>16.2%}{embed:>18.0%}")
    print(f"\nFisher from training images instead: {np.mean(memorised):.1%} of the held-out "
          f"prediction ({min(memorised):.1%}-{max(memorised):.1%}): memorised images say little")


if __name__ == "__main__":
    main()
