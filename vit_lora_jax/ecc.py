"""ECC on the stored bits: how much bit-flip noise a SEC or SECDED code removes, and where.

    python -m vit_lora_jax.ecc

``bitflips.py`` shows that 4-bit indices in one-bit cells need raw bit error rates around 0.1%
before flips add as much noise as clustering, and that one bit plane carries most of that noise.
The usual fix in SRAM and DRAM is a single-error-correcting code over each word, such as the
(72, 64) SECDED code of ECC DIMMs. This module computes, without sampling, what such a code
leaves behind, and what that does to the weights.

Error rate after decoding. A linear code's decoder sees only the syndrome s = H e of the error
pattern e, so what it does depends on e alone, never on the data. With every stored bit (data
and check bits) flipping independently with probability p, s is a sum over GF(2) of independent
columns of H, and its distribution is an XOR-convolution of n two-point distributions. The
Walsh-Hadamard transform turns that into a product, so ``syndrome_pmf`` is exact at the cost
of one 2^r-point transform for r check bits. The decoder flips bit i when s equals column i,
does nothing when s = 0, and otherwise reports a detected, uncorrectable error and leaves the
word as read. So bit i reads wrong after decoding with probability

    q_i = p P(s' != 0) + (1 - p) P(s' = h_i),

where s' is the syndrome of the other n - 1 bits: either i flipped and the decoder does not
undo it, or i did not flip and the decoder flips it anyway (a miscorrection). For SECDED the
leading term is p (n - 1) p: a double error is detected and left in place, so the residual
rate falls with p^2 and the code helps only while (n - 1) p is well below 1. A SEC code also
miscorrects some double errors into triple errors. Past a raw rate of a few percent
(``crossover``), miscorrected multi-bit errors make every code worse than no code. Longer words
cost fewer check bits per data bit but leave more errors.

Effect on the weights. Codes are applied per bit plane: one word holds the same bit of k
weights, so a weight's bits sit in different words and fail independently, and each plane can
be protected or not. Weight j of a word sits at data position j in each of its planes, so its
bits fail at q_j (protected) or p (unprotected), and ``plane_noise`` averages the closed-form
noise of those per-bit rates (as in ``bitflips.bitflip_channel``) over the k positions. That is exact: noise is a sum over
weights, and each weight's bits are independent. Detected errors are left as read: erasing the
word instead would trade its two wrong bits for k unknown ones, which costs more.

So ECC and the noise analysis of ``bitflips.py`` combine: protect the planes that ``bit_energy``
says carry the noise, and the storage overhead is r / k bits per protected plane per weight.
Everything here is weight noise on synthetic matrices, as in the other analysis modules.
"""

from functools import lru_cache

import numpy as np

from .bitflips import _nbits, _words, bit_energy
from .clustering import cluster_tensor
from .codebook import _draws
from .cost import linear_layers


def _popcount(x):
    x = np.asarray(x, dtype=np.int64)
    count = np.zeros(x.shape, dtype=np.int64)
    while (x > 0).any():
        count += x & 1
        x = x >> 1
    return count


def _matrix(data_cols, r):
    """H with the data columns first and the identity for the r check bits last."""
    cols = np.concatenate([np.asarray(data_cols, dtype=np.int64), 1 << np.arange(r)])
    return ((cols[None, :] >> np.arange(r)[:, None]) & 1).astype(np.uint8)


def hamming_matrix(k):
    """Parity-check matrix of a shortened Hamming (SEC) code with k data bits and the fewest
    check bits r, 2^r - r - 1 >= k. Data columns are the vectors of weight 2 or more, lightest
    first; they are distinct and nonzero, so every single error is corrected."""
    r = 2
    while 2 ** r - r - 1 < k:
        r += 1
    cand = [v for v in range(1, 2 ** r) if _popcount(v) >= 2]
    cand.sort(key=lambda v: (_popcount(v), v))
    return _matrix(cand[:k], r)


def secded_matrix(k):
    """Parity-check matrix of a Hsiao SECDED code with k data bits and the fewest check bits r,
    2^(r-1) - r >= k: every column has odd weight, so a double error has a nonzero even syndrome
    that matches no column and is always detected. Data columns are the odd vectors of weight
    3 or more, lightest first (weight 3, then 5, ...). Hsiao also balances the row weights
    for gate depth; that changes no single- or double-error behaviour."""
    r = 3
    while 2 ** (r - 1) - r < k:
        r += 1
    cand = [v for v in range(1, 2 ** r) if _popcount(v) % 2 and _popcount(v) >= 3]
    cand.sort(key=lambda v: (_popcount(v), v))
    return _matrix(cand[:k], r)


CODES = {
    "SEC (71, 64)": lambda: hamming_matrix(64),
    "SECDED (39, 32)": lambda: secded_matrix(32),
    "SECDED (72, 64)": lambda: secded_matrix(64),
    "SECDED (137, 128)": lambda: secded_matrix(128),
}


def _columns(h):
    """Each column of H as an integer, row b giving bit b."""
    return (h.astype(np.int64) << np.arange(h.shape[0])[:, None]).sum(axis=0)


def _chi(h, p):
    """chi[u, j] = E[(-1)^(u . e_j h_j)] = 1 - 2p if u . h_j is odd, else 1."""
    u = np.arange(2 ** h.shape[0])
    odd = _popcount(u[:, None] & _columns(h)[None, :]) % 2
    return np.where(odd == 1, 1 - 2 * p, 1.0)


@lru_cache(maxsize=None)
def _hadamard(size):
    u = np.arange(size)
    return 1.0 - 2 * (_popcount(u[:, None] & u[None, :]) % 2)


def _inverse_wht(char):
    """Probabilities from their Walsh-Hadamard characteristic function, P(s) = 2^-r sum_u
    (-1)^(u.s) char(u). Works on the first axis, so several functions can go at once."""
    return _hadamard(char.shape[0]) @ char / char.shape[0]


def syndrome_pmf(h, p):
    """Exact distribution of the syndrome when every one of the n stored bits flips with
    probability p: entry s is P(H e = s), with row b of H giving bit b of s."""
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"bit error rate must be in [0, 1], got {p}")
    return _inverse_wht(_chi(h, p).prod(axis=1))


def residual(h, p):
    """What the decoder leaves when every stored bit flips with probability p.

    Returns (q, detected, silent): q[i] is the probability that bit i reads wrong after
    decoding (data bits first), ``detected`` the probability that a word is flagged as
    uncorrectable, and ``silent`` the probability that it decodes to a wrong word unflagged.
    """
    cols, n = _columns(h), h.shape[1]
    chi = _chi(h, p)
    # Characteristic function of the other n - 1 bits, for each i, as prefix x suffix products
    # (dividing chi out would fail at p = 1/2, where a factor is zero).
    ones = np.ones((chi.shape[0], 1))
    before = np.cumprod(np.hstack([ones, chi[:, :-1]]), axis=1)
    after = np.cumprod(np.hstack([ones, chi[:, :0:-1]]), axis=1)[:, ::-1]
    others = _inverse_wht(before * after)                  # others[s, i] = P(s' = s)
    q = p * (1 - others[0]) + (1 - p) * others[cols, np.arange(n)]
    pmf = syndrome_pmf(h, p)
    matched = np.zeros(pmf.size, dtype=bool)
    matched[cols] = True
    matched[0] = True
    detected = float(pmf[~matched].sum())
    correct = (1 - p) ** n + n * p * (1 - p) ** (n - 1)    # no error, or one the decoder fixes
    return np.clip(q, 0, 1), detected, max(0.0, 1 - detected - correct)


def encode(h, data):
    """Codewords for rows of data bits: H = [A | I] is systematic, so the check bits are A d."""
    r = h.shape[0]
    data = np.asarray(data, dtype=np.int64)
    checks = data @ h[:, :-r].T.astype(np.int64) % 2
    return np.concatenate([data, checks], axis=-1).astype(np.uint8)


def decode(h, received):
    """(corrected words, detected flags) for rows of received bits: flip the bit whose column
    equals the syndrome, and flag a nonzero syndrome that matches no column."""
    received = np.asarray(received, dtype=np.uint8)
    s = received.astype(np.int64) @ h.T.astype(np.int64) % 2
    s = (s << np.arange(h.shape[0])).sum(axis=-1)
    position = np.full(2 ** h.shape[0], -1)
    position[_columns(h)] = np.arange(h.shape[1])
    fix = position[s]
    out = received.copy()
    rows = np.nonzero(fix >= 0)[0]
    out[rows, fix[rows]] ^= 1
    return out, (s != 0) & (fix < 0)


def sample_residual(h, p, words, seed=0):
    """The same three numbers as ``residual``, from encoding ``words`` random data words,
    flipping each stored bit with probability p, and decoding. Independent of the transform,
    and uses real data, so the tests also check that only the error pattern matters."""
    rng = np.random.default_rng(seed)
    sent = encode(h, rng.integers(0, 2, (words, h.shape[1] - h.shape[0])))
    got, detected = decode(h, sent ^ (rng.random(sent.shape) < p))
    wrong = got != sent
    silent = ~detected & wrong.any(axis=1)
    return wrong.mean(axis=0), float(detected.mean()), float(silent.mean())


def data_rates(h, p):
    """Residual bit error rate at each of the k data positions of a word."""
    k = h.shape[1] - h.shape[0]
    return residual(h, p)[0][:k]


def crossover(h, lo=1e-6, hi=0.25, iters=60):
    """Raw bit error rate above which the mean residual data-bit rate exceeds the raw rate,
    so the code makes the bits worse (None if it never does below ``hi``)."""
    gain = lambda p: data_rates(h, p).mean() - p
    if gain(hi) <= 0:
        return None
    for _ in range(iters):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if gain(mid) <= 0 else (lo, mid)
    return float(np.sqrt(lo * hi))


def mask_energy(w, codebook, indices, code="binary"):
    """Squared error / ||w||^2, summed over cells, if every cell's stored word were XORed with
    error mask e: one entry per mask. The expected noise of any independent bit flips is the
    average of these, weighted by each mask's probability."""
    c = np.asarray(codebook, dtype=np.float64)
    k = len(c)
    words = _words(code, k)
    level_of = np.argsort(words)
    n = np.bincount(np.ravel(indices), minlength=k)
    total = np.sum(np.asarray(w, dtype=np.float64) ** 2)
    return np.array([n @ (c[level_of[words ^ e]] - c) ** 2 for e in range(k)]) / total


def _mask_probs(rates):
    """P(mask e) for independent bits with the given rates; ``rates`` is (..., nbits)."""
    rates = np.asarray(rates, dtype=np.float64)
    nbits = rates.shape[-1]
    flipped = (np.arange(2 ** nbits)[:, None] >> np.arange(nbits)) & 1       # (masks, bits)
    r = rates[..., None, :]
    return np.prod(np.where(flipped == 1, r, 1 - r), axis=-1)


def plane_noise(w, codebook, indices, p, code="binary", planes=(), h=None, energy=None):
    """Expected fault noise / ||w||^2 when every stored bit flips with probability p and the
    bit planes in ``planes`` (0 is the least significant) are protected by the code with
    parity-check matrix ``h``, one word per plane per k weights. ``energy`` is
    ``mask_energy`` for these weights, if already computed."""
    nbits = _nbits(len(codebook))
    if energy is None:
        energy = mask_energy(w, codebook, indices, code)
    planes = set(planes)
    q = data_rates(h, p) if planes else np.array([p])
    rates = np.array([[qj if b in planes else p for b in range(nbits)] for qj in q])
    return float((_mask_probs(rates) @ energy).mean())


def break_even(w, codebook, indices, code="binary", planes=(), h=None, lo=1e-7, hi=0.2,
               iters=50):
    """Raw bit error rate at which fault noise equals clustering noise."""
    c = np.asarray(codebook, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    cluster = np.sum((c[indices] - w) ** 2) / np.sum(w ** 2)
    energy = mask_energy(w, c, indices, code)
    above = lambda p: plane_noise(w, c, indices, p, code, planes, h, energy) > cluster
    if not above(hi):
        return hi
    for _ in range(iters):
        mid = np.sqrt(lo * hi)
        lo, hi = (lo, mid) if above(mid) else (mid, hi)
    return float(np.sqrt(lo * hi))


def ranked_planes(codebook, indices, code="binary"):
    """Bit planes from the costliest to the cheapest, by first-order share of the noise."""
    return [int(b) for b in np.argsort(-bit_energy(codebook, indices, code), kind="stable")]


def overhead(h, planes):
    """Extra stored bits per weight: r check bits per k data bits, for each protected plane."""
    r = h.shape[0]
    return len(planes) * r / (h.shape[1] - r)


def adapter_bits_per_weight(rank=4, bits=16):
    """Storage of rank-r LoRA adapters on every Linear, per clustered weight."""
    layers = linear_layers(1)
    adapters = sum(rank * (d_in + d_out) for _, _, d_in, d_out in layers)
    weights = sum(d_in * d_out for _, _, d_in, d_out in layers)
    return adapters * bits / weights


def main():
    print("Residual bit error rate after decoding, mean over data positions")
    print(f"  {'code':<20}{'check bits/bit':>15}" + "".join(
        f"{f'p = {p:g}':>12}" for p in (1e-4, 1e-3, 1e-2)) + f"{'crossover':>12}")
    for name, make in CODES.items():
        h = make()
        r, k = h.shape[0], h.shape[1] - h.shape[0]
        rates = [data_rates(h, p).mean() for p in (1e-4, 1e-3, 1e-2)]
        x = crossover(h)
        print(f"  {name:<20}{r / k:>15.1%}" + "".join(f"{v:>12.2e}" for v in rates)
              + f"{(f'{x:.2%}' if x else '-'):>12}")
    h = secded_matrix(64)
    _, det, silent = residual(h, 1e-3)
    print(f"  SECDED (72, 64) at p = 1e-3: {det:.2e} of words flagged, {silent:.2e} silently wrong")

    print("\nRaw bit error rate at which faults add as much noise as clustering, K=16, with "
          "SECDED (72, 64)")
    print("on the costliest planes first; synthetic 192x384 matrices, mean over 5 seeds")
    dists, maps = ("normal", "Student t, 4 dof"), ("binary", "folded")
    print(f"  {'':<26}{'bits/weight':>12}" + "".join(f"{f'{d}, {m}':>26}" for d in dists
                                                       for m in maps))
    draws = {d: [cluster_tensor(_draws(s)[d]) + (_draws(s)[d],) for s in range(5)]
             for d in dists}
    for count in range(5):
        cells = []
        for d in dists:
            for m in maps:
                vals = []
                for cb, idx, w in draws[d]:
                    planes = ranked_planes(cb, idx, m)[:count]
                    vals.append(break_even(w, cb, idx, m, planes, h))
                cells.append(np.mean(vals))
        label = "no ECC" if count == 0 else f"{count} costliest plane{'s' * (count > 1)}"
        print(f"  {label:<26}{4 + overhead(h, range(count)):>12.3f}"
              + "".join(f"{v:>26.3%}" for v in cells))
    print(f"\nFor scale: rank-4 LoRA adapters on all 38 Linears in FP16 store "
          f"{adapter_bits_per_weight():.2f} bits per clustered weight.")


if __name__ == "__main__":
    main()
