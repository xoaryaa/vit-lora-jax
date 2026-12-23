import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from vit_lora_jax import plot
from vit_lora_jax.perturb import sweep_table

ROOT = Path(__file__).parents[1]
RESULTS = ROOT / "results"


def test_series_matches_the_result_files():
    s = plot.series(RESULTS)
    runs = json.loads((RESULTS / "fault_sweep.json").read_text())
    assert list(s["p"]) == sorted({r["p"] for r in runs})
    assert sum(len(a) for a in s["points"]) == len(runs)
    at_half = [100 * r["test_acc"] for r in runs if r["p"] == 0.5]
    assert s["mean"][-1] == pytest.approx(np.mean(at_half))
    assert s["std"][-1] == pytest.approx(np.std(at_half, ddof=1))
    assert s["std"][0] == 0                      # one fault-free point, no spread

    # The dashed line is the README's prediction table, drawn as accuracy.
    for (p, _, predicted, measured), acc, mean in zip(sweep_table(RESULTS), s["predicted"],
                                                      s["mean"]):
        assert s["clean"] - acc == pytest.approx(predicted)
        assert s["clean"] - mean == pytest.approx(measured)
    # And it is a straight line through the fault-free point, with slope 12 * drop0 per unit p.
    assert np.allclose(np.diff(s["predicted"]) / np.diff(s["p"]), -12 * s["drop0"])
    assert s["predicted"][0] == pytest.approx(s["mean"][0])


def test_each_lora_arrow_starts_on_its_sweep_pattern():
    s = plot.series(RESULTS)
    assert [rate for rate, _, _ in s["lora"]] == [0.0, 0.1, 0.5]
    for rate, before, _ in s["lora"]:
        i = list(s["p"]).index(rate)
        assert before in s["points"][i]


def test_mismatched_result_files_are_refused(tmp_path):
    shutil.copytree(RESULTS, tmp_path / "results")
    path = tmp_path / "results" / "lora_results.json"
    runs = json.loads(path.read_text())
    next(r for r in runs if r["label"].startswith("p=0.5"))["before"] += 0.01
    path.write_text(json.dumps(runs))
    with pytest.raises(ValueError, match="seed=132"):
        plot.series(tmp_path / "results")


def test_figure_renders_and_is_reproducible(tmp_path):
    pytest.importorskip("matplotlib")
    a = plot.main(["--out", str(tmp_path / "a.png")])
    b = plot.main(["--out", str(tmp_path / "b.png")])
    assert a == b == 0
    assert (tmp_path / "a.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    # No timestamp in the metadata, so the same inputs give the same bytes.
    assert (tmp_path / "a.png").read_bytes() == (tmp_path / "b.png").read_bytes()


def test_readme_shows_the_committed_figure():
    assert "](figures/fault_sweep.png)" in (ROOT / "README.md").read_text()
    assert (ROOT / "figures" / "fault_sweep.png").is_file()
