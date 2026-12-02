import numpy as np
import pytest

from vit_lora_jax.faults import apply_pattern, count_faulted, generate_fault_pattern

K = 16


def make_encoding(seed=0):
    rng = np.random.default_rng(seed)
    enc = {}
    for path, shape in [(("blocks", 0, "fc1", "kernel"), (192, 384)),
                        (("blocks", 0, "attn", "q", "kernel"), (192, 192)),
                        (("head", "kernel"), (192, 10))]:
        cb = np.sort(rng.normal(size=K)).astype(np.float32)
        idx = rng.integers(0, K, size=shape).astype(np.uint8)
        enc[path] = (cb, idx)
    return enc


def test_zero_rate_has_no_faults():
    enc = make_encoding()
    pat = generate_fault_pattern(enc, 0.0, seed=42)
    assert count_faulted(pat) == 0
    levels = apply_pattern(enc, pat)
    for path, (_, idx) in enc.items():
        np.testing.assert_array_equal(levels[path], idx)


def test_same_seed_same_pattern():
    enc = make_encoding()
    a = generate_fault_pattern(enc, 0.05, seed=7)
    b = generate_fault_pattern(enc, 0.05, seed=7)
    for path in enc:
        np.testing.assert_array_equal(a[path][0], b[path][0])
        np.testing.assert_array_equal(a[path][1], b[path][1])


def test_faults_move_exactly_one_level():
    enc = make_encoding()
    levels = apply_pattern(enc, generate_fault_pattern(enc, 0.3, seed=1))
    for path, (_, idx) in enc.items():
        diff = levels[path].astype(np.int16) - idx.astype(np.int16)
        assert set(np.unique(np.abs(diff))) <= {0, 1}
        assert levels[path].min() >= 0 and levels[path].max() <= K - 1


def test_boundary_levels_move_inward():
    cb = np.arange(K, dtype=np.float32)
    idx = np.array([0] * 500 + [K - 1] * 500, dtype=np.uint8).reshape(10, 100)
    enc = {("w", "kernel"): (cb, idx)}
    lv = apply_pattern(enc, generate_fault_pattern(enc, 1.0, seed=3))[("w", "kernel")]
    flat_before, flat_after = idx.reshape(-1), lv.reshape(-1)
    assert np.all(flat_after[flat_before == 0] == 1)
    assert np.all(flat_after[flat_before == K - 1] == K - 2)


def test_realized_rate_close_to_p():
    enc = make_encoding()
    n_cells = sum(idx.size for _, idx in enc.values())
    for p in (0.01, 0.1, 0.5):
        rate = count_faulted(generate_fault_pattern(enc, p, seed=11)) / n_cells
        sd = np.sqrt(p * (1 - p) / n_cells)
        assert abs(rate - p) < 5 * sd


def test_interior_moves_are_balanced():
    cb = np.arange(K, dtype=np.float32)
    idx = np.full((200, 200), 8, dtype=np.uint8)          # all interior cells
    enc = {("w", "kernel"): (cb, idx)}
    lv = apply_pattern(enc, generate_fault_pattern(enc, 1.0, seed=5))[("w", "kernel")]
    up = np.mean(lv == 9)
    assert abs(up - 0.5) < 0.02 and np.all((lv == 7) | (lv == 9))


def test_apply_does_not_modify_encoding():
    enc = make_encoding()
    before = {p: idx.copy() for p, (_, idx) in enc.items()}
    apply_pattern(enc, generate_fault_pattern(enc, 0.5, seed=2))
    for path, (_, idx) in enc.items():
        np.testing.assert_array_equal(idx, before[path])


def test_rejects_bad_rate():
    with pytest.raises(ValueError):
        generate_fault_pattern(make_encoding(), 1.5, seed=0)
