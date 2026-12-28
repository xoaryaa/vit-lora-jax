import numpy as np
import pytest

from vit_lora_jax.clustering import cluster_tensor
from vit_lora_jax.faults import apply_pattern, count_faulted, generate_fault_pattern
from vit_lora_jax.lines import (address_map, generate_line_pattern, main, rank_bound,
                                rank_needed, removable_share)
from vit_lora_jax.repair import random_noise_ceiling


@pytest.fixture(scope="module")
def kernel():
    """A K=16 clustered 48x96 kernel."""
    cb, idx = cluster_tensor(np.random.default_rng(3).normal(size=(48, 96)))
    return {"w": (cb, idx)}


def noise_of(enc, pattern):
    cb, idx = enc["w"]
    return (cb[apply_pattern(enc, pattern)["w"]] - cb[idx]).astype(np.float64)


def test_address_maps():
    np.testing.assert_array_equal(address_map((3, 4), "C"), np.arange(12))
    # Column-major: consecutive addresses walk down a column.
    np.testing.assert_array_equal(address_map((3, 4), "F")[:6], [0, 4, 8, 1, 5, 9])
    a, b = address_map((5, 7), "scrambled", 1), address_map((5, 7), "scrambled", 1)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(np.sort(a), np.arange(35))
    with pytest.raises(ValueError):
        address_map((3, 4), "diagonal")


@pytest.mark.parametrize("order, axis", [("C", 1), ("F", 0)])
def test_aligned_lines_are_whole_rows_or_columns(kernel, order, axis):
    shape = kernel["w"][1].shape
    pos, after = generate_line_pattern(kernel, 3, 0, order=order)["w"]
    lines = np.unique(pos // shape[1] if axis == 1 else pos % shape[1])
    assert lines.size == 3 and pos.size == 3 * shape[axis]   # every cell of a line moves
    before = kernel["w"][1].reshape(-1)[pos].astype(int)
    assert np.all(np.abs(after.astype(int) - before) == 1)
    assert after.max() < len(kernel["w"][0])
    assert np.all(np.diff(pos) > 0)


def test_stuck_lines_read_one_level_and_list_only_changed_cells(kernel):
    shape = kernel["w"][1].shape
    pos, after = generate_line_pattern(kernel, 5, 2, mode="stuck")["w"]
    before = kernel["w"][1].reshape(-1)[pos]
    assert np.all(after != before)
    for row in np.unique(pos // shape[1]):
        assert np.unique(after[pos // shape[1] == row]).size == 1


def test_patterns_are_reproducible_and_seeded(kernel):
    enc = {**kernel, "v": kernel["w"]}
    p1, p2 = (generate_line_pattern(enc, 4, 9, order="scrambled") for _ in range(2))
    for path in enc:
        for x, y in zip(p1[path], p2[path]):
            np.testing.assert_array_equal(x, y)
    other = generate_line_pattern(enc, 4, 10, order="scrambled")
    assert not np.array_equal(p1["w"][0], other["w"][0])


@pytest.mark.parametrize("kwargs", [dict(order="C"), dict(order="F"), dict(mode="stuck"),
                                    dict(order="C", line_len=64), dict(order="scrambled"),
                                    dict(order="F", line_len=40)])
def test_noise_rank_never_exceeds_the_bound(kernel, kwargs):
    pattern = generate_line_pattern(kernel, 4, 1, **kwargs)
    noise = noise_of(kernel, pattern)
    assert np.linalg.matrix_rank(noise) <= rank_bound(pattern["w"][0], noise.shape)


@pytest.mark.parametrize("order", ["C", "F"])
def test_rank_n_adapter_cancels_n_aligned_lines(kernel, order):
    noise = noise_of(kernel, generate_line_pattern(kernel, 4, 5, order=order))
    assert np.linalg.matrix_rank(noise) == 4
    assert removable_share(noise, 4) == pytest.approx(1.0, abs=1e-9)
    assert removable_share(noise, 3) < 1 - 1e-3
    assert rank_needed(noise, 1.0) == 4


def test_a_line_that_straddles_two_rows_costs_two_ranks(kernel):
    # 64-cell lines in 96-cell rows: line 1 covers cells 64..127, the end of row 0 and
    # the start of row 1.
    idx = kernel["w"][1]
    before = idx.reshape(-1)[64:128]
    pattern = {"w": (np.arange(64, 128), np.where(before < 15, before + 1, 14).astype(np.uint8))}
    assert rank_bound(pattern["w"][0], idx.shape) == 2
    assert np.linalg.matrix_rank(noise_of(kernel, pattern)) == 2


def test_scrambling_makes_line_failures_as_hard_as_independent_faults():
    shape = (192, 192)
    cb, idx = cluster_tensor(np.random.default_rng(0).normal(size=shape))
    enc = {"w": (cb, idx)}
    lines = generate_line_pattern(enc, 4, 7, order="scrambled")
    cells = generate_fault_pattern(enc, count_faulted(lines) / idx.size, 7)
    shares = [removable_share(noise_of(enc, p), 4) for p in (lines, cells)]
    assert shares[0] == pytest.approx(shares[1], rel=0.2)
    # Sparse noise is a little more compressible than dense noise, but not much.
    assert random_noise_ceiling(*shape, 4) < shares[0] < 0.15


def test_rank_needed_is_the_smallest_rank_that_reaches_the_share(kernel):
    noise = noise_of(kernel, generate_fault_pattern(kernel, 0.3, 0))
    r = rank_needed(noise, 0.5)
    assert removable_share(noise, r) >= 0.5 > removable_share(noise, r - 1)


def test_bad_arguments(kernel):
    with pytest.raises(ValueError):
        generate_line_pattern(kernel, 49, 0)                 # only 48 rows
    with pytest.raises(ValueError):
        generate_line_pattern(kernel, 1, 0, mode="open")
    assert count_faulted(generate_line_pattern(kernel, 0, 0)) == 0


def test_main_prints_both_layers(capsys):
    main()
    out = capsys.readouterr().out
    assert "192x192" in out and "192x384" in out and "scrambled" in out
