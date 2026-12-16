"""Symmetric weight-only INT8 quantization, and the storage accounting for the README.

Each Linear kernel W (shape ``(d_in, d_out)``, as in ``nnx.Linear``) is stored as int8
codes q and FP32 scales s, with

    s = max|W| / 127,    q = clip(round(W / s), -127, 127),    W_hat = q * s

taken over each output channel (one scale per column of W) or over the whole tensor.
The range is symmetric, so code -128 is never used and q(-W) = -q(W). Rounding to the
nearest code bounds the error by half a step: |W - W_hat| <= s / 2 element by element.
A column that is all zero gets s = 1 / 127 instead of 0, so there is no division by zero.

Only kernels are quantized. Biases, LayerNorm parameters and the positional embedding
stay in FP32, the same split as the clustering in ``clustering.py``. ``quantize_params``
fake-quantizes (stores W_hat in FP32), so it measures the accuracy of INT8 weights, not
INT8 speed.

``quantize_params`` is the notebook's ``quantize_int8`` (cell 22), moved here so it can be
tested without a GPU. ``storage_breakdown`` computes the logical weight sizes in the
README's deployment table from the parameter shapes.
"""

import math

import numpy as np

from .clustering import _copy, get, kernel_paths

QMAX = 127

FORMATS = ("fp32", "int8_per_channel", "int8_per_tensor", "clustered")


def quantize_kernel(w, per_channel=True):
    """Quantize one kernel ``(d_in, d_out)``: returns int8 codes and FP32 scales.

    The scales have shape ``(1, d_out)`` per channel and ``()`` per tensor, so
    ``codes * scales`` broadcasts back to the kernel's shape.
    """
    w = np.asarray(w, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"expected a (d_in, d_out) kernel, got shape {w.shape}")
    s = np.abs(w).max(axis=0, keepdims=True) if per_channel else np.abs(w).max()
    s = (np.where(s == 0, np.float32(1.0), s) / np.float32(QMAX)).astype(np.float32)
    codes = np.clip(np.round(w / s), -QMAX, QMAX).astype(np.int8)
    return codes, s


def dequantize(codes, scales):
    """Reconstruct FP32 weights from int8 codes and their scales."""
    return (codes.astype(np.float32) * scales).astype(np.float32)


def fake_quantize(w, per_channel=True):
    """Round a kernel to its INT8 grid and return it in FP32."""
    return dequantize(*quantize_kernel(w, per_channel))


def quantize_params(params, per_channel=True):
    """Return a copy of a ViT param dict with every kernel fake-quantized to INT8.

    ``params`` is the nested dict from ``nnx.to_pure_dict`` (e.g. ``lora.fold`` output)
    and is not modified. The result loads with ``model.model_from``.
    """
    out = _copy(params)
    for path in kernel_paths(out):
        get(out, path[:-1])[path[-1]] = fake_quantize(get(out, path), per_channel)
    return out


def _leaves(params):
    if isinstance(params, dict):
        for value in params.values():
            yield from _leaves(value)
    else:
        yield params


def storage_breakdown(params, fmt, *, k=16, adapter_params=0):
    """Logical weight storage in bytes, by component, for one deployment format.

    ``fmt`` is one of ``FORMATS``:

    - ``"fp32"``: every parameter as FP32.
    - ``"int8_per_channel"`` / ``"int8_per_tensor"``: kernels as int8 codes plus FP32
      scales (one per output channel, or one per kernel).
    - ``"clustered"``: kernels as packed ceil(log2 k)-bit indices plus one FP32 codebook of
      k entries per kernel, and ``adapter_params`` FP32 LoRA weights kept unmerged.

    Non-kernel parameters (biases, LayerNorm, positional embedding) are FP32 in every
    format. File and alignment overhead is not counted. Returns a dict of components and
    their ``"total"``.
    """
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt!r}; expected one of {FORMATS}")
    if adapter_params and fmt != "clustered":
        raise ValueError("adapters are only kept unmerged in the clustered format")
    kernels = [np.shape(get(params, p)) for p in kernel_paths(params)]
    n_kernel = sum(math.prod(s) for s in kernels)
    n_total = sum(int(np.size(leaf)) for leaf in _leaves(params))
    parts = {"fp32_other": 4 * (n_total - n_kernel)}
    if fmt == "fp32":
        parts["kernels"] = 4 * n_kernel
    elif fmt == "clustered":
        bits = max(1, math.ceil(math.log2(k)))
        parts["kernels"] = sum(math.ceil(math.prod(s) * bits / 8) for s in kernels)
        parts["codebooks"] = 4 * k * len(kernels)
        parts["adapters"] = 4 * adapter_params
    else:
        parts["kernels"] = n_kernel
        n_scales = sum(s[-1] for s in kernels) if fmt == "int8_per_channel" else len(kernels)
        parts["scales"] = 4 * n_scales
    parts["total"] = sum(parts.values())
    return parts
