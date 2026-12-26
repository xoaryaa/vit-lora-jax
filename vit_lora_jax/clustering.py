"""K-means weight clustering and decoding for the ViT's linear layers.

Every ``kernel`` of an ``nnx.Linear`` (attention q/k/v/o, MLP fc1/fc2, patch embedding,
classifier head) is clustered on its own into K levels with 1-D K-means. Biases,
LayerNorm parameters and the positional embedding stay in FP32.

The codebook is sorted, so index i is physical level i (the i-th smallest centroid).
That ordering is what makes the adjacent-level fault model in ``faults.py`` meaningful:
a +-1 change in the stored index moves the weight to the neighbouring centroid.

This code was moved out of the notebook so it can be tested without a GPU, and the
notebook now imports it (cells 11-12). It needs only NumPy and scikit-learn. Parameters are the nested plain
dicts produced by ``nnx.to_pure_dict``.
"""

import numpy as np
from sklearn.cluster import KMeans

K = 16

# encoding: {path: (codebook float32 (K,), indices uint8 with the kernel's shape)}


def kernel_paths(params, prefix=()):
    """Yield the path (tuple of keys) of every ``kernel`` leaf in a nested param dict."""
    for key, value in params.items():
        path = prefix + (key,)
        if isinstance(value, dict):
            yield from kernel_paths(value, path)
        elif key == "kernel":
            yield path


def get(params, path):
    """Look up a leaf by its path."""
    for key in path:
        params = params[key]
    return params


def cluster_tensor(w, k=K, seed=42):
    """Cluster one weight tensor into k levels.

    Returns ``(codebook, indices)``: the codebook is the k centroids in ascending
    order, and indices (uint8, same shape as ``w``) select a centroid per weight.
    Mirrors the lab's ``cluster_tensor`` settings (k-means++, 3 inits, Lloyd).
    """
    if not 2 <= k <= 256:
        raise ValueError(f"k must be in [2, 256] to fit uint8 indices, got {k}")
    km = KMeans(n_clusters=k, init="k-means++", n_init=3, max_iter=100, tol=1e-4,
                random_state=seed, algorithm="lloyd").fit(np.asarray(w).reshape(-1, 1))
    centers = km.cluster_centers_.reshape(-1)
    order = np.argsort(centers, kind="stable")       # level i = i-th smallest value
    remap = np.empty(k, dtype=np.int64)
    remap[order] = np.arange(k)
    codebook = centers[order].astype(np.float32)
    indices = remap[km.labels_].astype(np.uint8).reshape(np.shape(w))
    return codebook, indices


def encode_params(params, k=K, seed=42):
    """Cluster every kernel in ``params``.

    Kernels are visited in sorted path order and the i-th one uses seed ``seed + i``,
    matching the notebook's original inline loop, so the encoding is reproducible.
    """
    paths = sorted(kernel_paths(params), key=str)
    return {p: cluster_tensor(get(params, p), k=k, seed=seed + i)
            for i, p in enumerate(paths)}


def _copy(params):
    if isinstance(params, dict):
        return {key: _copy(value) for key, value in params.items()}
    return np.array(params, copy=True)


def decode(params, encoding, levels=None):
    """Return a copy of ``params`` with each clustered kernel replaced by its codebook values.

    ``levels`` optionally gives faulted indices per path (from ``faults.apply_pattern``);
    without it the clean indices in ``encoding`` are used. ``params`` is not modified.
    """
    out = _copy(params)
    for path, (codebook, idx) in encoding.items():
        lv = idx if levels is None else levels[path]
        get(out, path[:-1])[path[-1]] = codebook[lv]
    return out
