"""LoRA adapters for the ViT's linear layers, and folding them back into the weights.

``LoRALinear`` wraps an ``nnx.Linear`` and adds a rank-r branch:

    y = x W + b + (alpha / r) * (x A) B,    A: (d_in, r), B: (r, d_out)

A is Kaiming-uniform and B starts at zero, so a freshly wrapped model computes exactly
the same function as the base model. That is what lets the notebook check that the
accuracy "before LoRA" equals the faulty model's accuracy.

A and B are ``nnx.LoRAParam`` variables. ``LoRAParam`` is a subclass of ``nnx.Param``, so
an optimizer built with ``wrt=nnx.LoRAParam`` trains only the adapters, and ``FROZEN``
selects the base weights that must stay unchanged.

Folding computes W' = W + (alpha / r) * A B once and returns a plain ViT param dict, which
removes the extra branch at inference but means rewriting the stored base weights.

This code was moved out of the notebook so it can be tested without a GPU, and the
notebook now imports it (cells 16 and 22). ``fold`` reads the scale from the modules instead
of taking it by hand.
"""

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

# Base weights of a LoRA-wrapped model: every Param that is not an adapter.
FROZEN = nnx.All(nnx.Param, nnx.Not(nnx.LoRAParam))


class LoRALinear(nnx.Module):
    """``base(x) + (alpha / rank) * (x @ a) @ b``, with ``b`` initialised to zero."""

    def __init__(self, base, rank, alpha, *, rngs):
        if rank < 1:
            raise ValueError(f"rank must be >= 1, got {rank}")
        self.base = base
        d_in, d_out = base.in_features, base.out_features
        bound = 1 / np.sqrt(d_in)        # = torch kaiming_uniform_(a=sqrt(5)), as in the lab repo
        self.a = nnx.LoRAParam(jax.random.uniform(rngs.params(), (d_in, rank),
                                                  minval=-bound, maxval=bound))
        self.b = nnx.LoRAParam(jnp.zeros((rank, d_out)))
        self.scale = alpha / rank

    def __call__(self, x):
        return self.base(x) + self.scale * ((x @ self.a) @ self.b)


def attach_lora(model, rank=4, alpha=4.0, seed=0):
    """Wrap every Linear of a ``model.ViT`` in place (38 layers by default) and return it.

    Wrapped: patch embedding, classifier head, and q, k, v, o, fc1, fc2 in every block.
    """
    rngs = nnx.Rngs(seed)
    wrap = lambda lin: LoRALinear(lin, rank, alpha, rngs=rngs)
    model.embed, model.head = wrap(model.embed), wrap(model.head)
    for blk in model.blocks:
        for name in ("q", "k", "v", "o"):
            setattr(blk.attn, name, wrap(getattr(blk.attn, name)))
        blk.fc1, blk.fc2 = wrap(blk.fc1), wrap(blk.fc2)
    return model


def adapter_count(model):
    """Number of trainable adapter scalars (A and B of every LoRALinear)."""
    return sum(p.size for p in jax.tree.leaves(nnx.state(model, nnx.LoRAParam)))


def fold_params(params, scale):
    """Fold adapters in a pure param dict: {base, a, b} -> {kernel: W + scale*A B, bias}.

    ``params`` is ``nnx.to_pure_dict(nnx.state(lora_model))``. The result has the plain
    ViT layout, so ``model.model_from`` can load it. Every adapter uses the same ``scale``.
    """
    if isinstance(params, dict):
        if {"base", "a", "b"} <= params.keys():
            base = params["base"]
            a, b = np.asarray(params["a"]), np.asarray(params["b"])
            return {"kernel": np.asarray(base["kernel"]) + scale * (a @ b),
                    "bias": np.asarray(base["bias"])}
        return {k: fold_params(v, scale) for k, v in params.items()}
    return np.asarray(params)


def fold(model):
    """Fold a LoRA-wrapped model into a plain ViT param dict, using the modules' own scale."""
    scales = {m.scale for _, m in nnx.iter_modules(model) if isinstance(m, LoRALinear)}
    if not scales:
        raise ValueError("model has no LoRALinear layers to fold")
    if len(scales) > 1:
        raise ValueError(f"adapters use different scales {sorted(scales)}; fold them per layer")
    return fold_params(nnx.to_pure_dict(nnx.state(model)), scales.pop())
