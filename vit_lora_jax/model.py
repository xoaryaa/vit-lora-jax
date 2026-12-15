"""The small Vision Transformer used for every experiment, in Flax NNX.

ViT with 4x4 patches (64 tokens for a 32x32 image), width 192, 6 pre-LayerNorm blocks,
3 heads, MLP width 384 and global average pooling over tokens (no class token). The
default configuration has 1,806,154 parameters.

q, k and v are separate ``nnx.Linear`` layers instead of one fused qkv projection, so
each projection is its own kernel: clustering (``clustering.py``) gives each one its own
codebook, and LoRA can adapt each one on its own.

This is the same code as the notebook (cells 5, 10 and 12), moved here so it can be
imported and tested without a GPU. The architecture is unchanged; ``patchify`` and
``model_from`` were pulled out of the notebook into named functions.
"""

import jax
import jax.numpy as jnp
from flax import nnx


def patchify(x, patch):
    """Split images (B, H, W, C) into flattened non-overlapping patches.

    Returns (B, (H // patch) * (W // patch), patch * patch * C). Patches are in
    row-major order over the patch grid, and each patch is flattened as (row, col, C).
    """
    B, H, W, C = x.shape
    p = patch
    return (x.reshape(B, H // p, p, W // p, p, C)
             .transpose(0, 1, 3, 2, 4, 5)
             .reshape(B, (H // p) * (W // p), p * p * C))


class Attention(nnx.Module):
    """Multi-head self-attention with separate q, k, v and output projections."""

    def __init__(self, dim, heads, *, rngs):
        self.heads = heads
        self.q = nnx.Linear(dim, dim, rngs=rngs)
        self.k = nnx.Linear(dim, dim, rngs=rngs)
        self.v = nnx.Linear(dim, dim, rngs=rngs)
        self.o = nnx.Linear(dim, dim, rngs=rngs)

    def __call__(self, x):
        B, N, D = x.shape
        h, d = self.heads, D // self.heads
        split = lambda t: t.reshape(B, N, h, d).transpose(0, 2, 1, 3)   # (B, h, N, d)
        q, k, v = split(self.q(x)), split(self.k(x)), split(self.v(x))
        att = jax.nn.softmax(q @ k.transpose(0, 1, 3, 2) / jnp.sqrt(d), axis=-1)
        out = (att @ v).transpose(0, 2, 1, 3).reshape(B, N, D)
        return self.o(out)


class Block(nnx.Module):
    """Pre-LayerNorm transformer block: x + attn(ln1(x)), then x + mlp(ln2(x))."""

    def __init__(self, dim, heads, mlp_dim, *, rngs):
        self.ln1 = nnx.LayerNorm(dim, rngs=rngs)
        self.attn = Attention(dim, heads, rngs=rngs)
        self.ln2 = nnx.LayerNorm(dim, rngs=rngs)
        self.fc1 = nnx.Linear(dim, mlp_dim, rngs=rngs)
        self.fc2 = nnx.Linear(mlp_dim, dim, rngs=rngs)

    def __call__(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.fc2(jax.nn.gelu(self.fc1(self.ln2(x))))
        return x


class ViT(nnx.Module):
    """Vision Transformer for 32x32 RGB images; returns class logits (B, num_classes)."""

    def __init__(self, *, patch=4, dim=192, depth=6, heads=3, mlp_dim=384,
                 num_classes=10, img=32, rngs):
        if img % patch:
            raise ValueError(f"image size {img} is not divisible by patch size {patch}")
        if dim % heads:
            raise ValueError(f"width {dim} is not divisible by {heads} heads")
        self.patch = patch
        n = (img // patch) ** 2
        self.embed = nnx.Linear(patch * patch * 3, dim, rngs=rngs)
        self.pos = nnx.Param(jax.random.normal(rngs.params(), (1, n, dim)) * 0.02)
        self.blocks = nnx.List([Block(dim, heads, mlp_dim, rngs=rngs) for _ in range(depth)])
        self.ln = nnx.LayerNorm(dim, rngs=rngs)
        self.head = nnx.Linear(dim, num_classes, rngs=rngs)

    def __call__(self, x):
        x = self.embed(patchify(x, self.patch)) + self.pos
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln(x).mean(axis=1))


def param_count(model, kind=nnx.Param):
    """Number of scalar parameters of the given variable type (default: all Params)."""
    return sum(p.size for p in jax.tree.leaves(nnx.state(model, kind)))


def model_from(params, **config):
    """Build a ViT and load a pure param dict into it (e.g. decoded or faulted weights).

    ``params`` is the nested dict from ``nnx.to_pure_dict(nnx.state(model, nnx.Param))``,
    possibly modified by ``clustering.decode``. ``config`` is passed to ``ViT`` and must
    match the shapes in ``params``. The initial random weights are all overwritten.
    """
    m = ViT(rngs=nnx.Rngs(0), **config)
    st = nnx.state(m, nnx.Param)
    nnx.replace_by_pure_dict(st, params)
    nnx.update(m, st)
    return m
