import json
import shutil
from pathlib import Path

import pytest

from vit_lora_jax import report
from vit_lora_jax.cost import linear_layers

ROOT = Path(__file__).parents[1]
RESULTS = ROOT / "results"
README = ROOT / "README.md"


@pytest.fixture
def copy(tmp_path):
    """A scratch README and results/ that the tests can edit."""
    shutil.copytree(RESULTS, tmp_path / "results")
    shutil.copy(README, tmp_path / "README.md")
    return tmp_path


def check(root):
    return report.main(["--check", "--readme", str(root / "README.md"),
                        "--results", str(root / "results")])


def test_readme_tables_match_results():
    """Fails if a README table was edited by hand or results/ changed without regenerating."""
    assert check(ROOT) == 0


def test_hand_edited_number_is_caught(copy):
    readme = copy / "README.md"
    readme.write_text(readme.read_text().replace("| 73.86% |", "| 74.86% |", 1))
    assert check(copy) == 1


def test_new_results_flow_into_the_readme(copy, capsys):
    sweep = copy / "results" / "fault_sweep.json"
    runs = json.loads(sweep.read_text())
    next(r for r in runs if r["p"] == 0.5)["test_acc"] -= 0.05
    sweep.write_text(json.dumps(runs))
    assert check(copy) == 1
    assert "-| 50% | 73.41 \u00b1 1.06% |" in capsys.readouterr().out

    args = ["--readme", str(copy / "README.md"), "--results", str(copy / "results")]
    assert report.main(args) == 0
    text = (copy / "README.md").read_text()
    assert "| 50% | 72.41 \u00b1 2.23% | \u22127.08 pp |" in text
    assert check(copy) == 0
    assert report.render(text, copy / "results") == text      # idempotent


def test_a_damaged_table_is_rebuilt_and_nothing_else_changes(copy):
    readme = (copy / "README.md").read_text()
    stripped = report.render(readme.replace("| 79.03 \u00b1 0.24% |", "| x |"), RESULTS)
    assert stripped == readme


@pytest.mark.parametrize("edit", [lambda t: t.replace("<!-- /report:fault_sweep -->", ""),
                                  lambda t: t + "\n<!-- report:fault_sweep -->\n\n"
                                                "<!-- /report:fault_sweep -->\n"],
                         ids=["missing", "duplicated"])
def test_every_table_is_marked_exactly_once(edit):
    with pytest.raises(ValueError, match="fault_sweep"):
        report.render(edit(README.read_text()), RESULTS)


def test_change_formatting():
    assert report._pp(0.062) == "+0.06 pp"
    assert report._pp(-0.026) == "\u22120.03 pp"          # typographic minus, as in the README
    assert report._pp(-0.004) == report._pp(0.004) == "0.00 pp"     # never "-0.00" or "+0.00"
    assert [report._rate(p) for p in (0, 0.001, 0.01, 0.5)] == ["0", "0.1%", "1%", "50%"]


def test_spread_is_sample_std_and_means_are_rounded_once(copy):
    sweep = copy / "results" / "fault_sweep.json"
    sweep.write_text(json.dumps([{"p": 0, "test_acc": 0.79496},
                                 {"p": 0.1, "test_acc": 0.70004},
                                 {"p": 0.1, "test_acc": 0.80004}]))
    table = report.fault_sweep(copy / "results")
    assert "2 patterns" in table
    # ddof=1: the std of {70, 80} is 7.07, not 5.00. The drop is 75.004 - 79.496 = -4.492,
    # which differs from subtracting the displayed values (75.00 - 79.50 = -4.50).
    assert "| 0 | 79.50% |" in table
    assert "| 10% | 75.00 \u00b1 7.07% | \u22124.49 pp |" in table


def test_unequal_pattern_counts_are_refused(copy):
    sweep = copy / "results" / "fault_sweep.json"
    sweep.write_text(json.dumps([{"p": 0, "test_acc": 0.8}, {"p": 0.1, "test_acc": 0.7},
                                 {"p": 0.2, "test_acc": 0.7}, {"p": 0.2, "test_acc": 0.6}]))
    with pytest.raises(ValueError, match="different numbers of patterns"):
        report.fault_sweep(copy / "results")


def test_unknown_run_label_is_refused(copy):
    runs = copy / "results" / "lora_results.json"
    runs.write_text(json.dumps([{"label": "p=0.1 rank=8", "adapters": 1, "before": 0, "after": 0}]))
    with pytest.raises(ValueError, match="rank=8"):
        report.load(copy / "results")


def test_hard_coded_rank_matches_the_saved_adapter_count():
    """LORA_RANK is not in results/, so pin it to the adapter count that is."""
    layers = linear_layers(1)
    _, runs = report.load(RESULTS)
    assert {r["adapters"] for r in runs.values()} == {
        report.LORA_RANK * sum(m + n for _, _, m, n in layers)}


def test_base_param_count_matches_the_model():
    pytest.importorskip("flax")
    from flax import nnx

    from vit_lora_jax.model import ViT, param_count
    assert param_count(ViT(rngs=nnx.Rngs(0))) == report.BASE_PARAMS


def test_prose_claims_match_results():
    """Numbers quoted in README sentences, outside the generated tables."""
    text = " ".join(README.read_text().split())
    sweep, runs = report.load(RESULTS)
    clustered = sum(sweep[0]) / len(sweep[0])
    mean = {p: sum(a) / len(a) for p, a in sweep.items()}
    assert f"about {100 * report.recovery_fraction(RESULTS):.0f}% of the fault damage" in text
    assert f"({100 * runs['clustered', 0.0, None]['after']:.2f}%)" in text
    assert f"At a 1% fault rate it loses {100 * (clustered - mean[0.01]):.2f} pp" in text
    assert f"it loses only {100 * (clustered - mean[0.5]):.1f} pp" in text
    clustering_cost = 100 * (runs["clean", None, None]["before"] - clustered)
    assert f"the {clustering_cost:.2f} pp cost of clustering" in text
