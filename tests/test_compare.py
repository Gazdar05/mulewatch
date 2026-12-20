"""Day 18 preparation: the comparison code (src/mulewatch/compare.py, scripts/compare_models.py) on toy data.

The locked parts are never opened here: unlocking is tested on made-up split files in a temporary folder.
Each test was proved by a planted bug that made it fail (docs/day18_checklist.md).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mulewatch import compare, metrics, splits
from test_splits import CUTS  # noqa: F401  (same made-up split as the Day 4 tests)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import compare_models as cm  # noqa: E402

D1, D2 = pd.Timestamp("2022-09-07"), pd.Timestamp("2022-09-08")


def world(n=400, seed=0):
    """Two days of n accounts, 10% positive. good separates them well, weak only a little."""
    rng = np.random.default_rng(seed)
    t = pd.DataFrame({"node_id": list(range(n)) * 2, "day": [D1] * n + [D2] * n})
    t["label"] = (rng.random(2 * n) < 0.1).astype(int)
    t = t.assign(is_hub=t["node_id"] < 2, listed=t["label"] == 1, continuing=False)
    key = t[["node_id", "day"]]
    return t, key.assign(score=3 * t["label"] + rng.normal(size=2 * n)), key.assign(score=0.5 * t["label"] + rng.normal(size=2 * n))


def test_every_model_is_measured_with_its_own_frozen_cutoff():
    truth, good, weak = world()
    out = compare.evaluate_all(truth, {"g": good, "w": weak}, {"g": 1.5, "w": 0.2}, "test", known=set(), draws=20)
    assert out.groupby("model")["f1_cutoff"].unique().map(list).to_dict() == {"g": [1.5], "w": [0.2]}
    alone = metrics.evaluate(truth, good, part="test", cutoff=1.5, known=set(), draws=20)
    got = out[out["model"] == "g"].drop(columns="model").reset_index(drop=True)
    pd.testing.assert_frame_equal(got, alone)
    with pytest.raises(ValueError, match="cut-off"):
        compare.evaluate_all(truth, {"g": good, "w": weak}, {"g": 1.5}, "test", known=set())
    with pytest.raises(ValueError, match="never here"):
        compare.evaluate_all(truth, {"g": good}, {"g": None}, "validation", known=set())


def test_paired_difference_is_zero_for_the_same_scores_and_clear_for_a_better_model():
    truth, good, weak = world()
    same = compare.paired_difference(truth, good, good.sample(frac=1, random_state=1))
    assert (same["difference"], same["low"], same["high"]) == (0, 0, 0)  # the same draws for both, whatever the row order
    d = compare.paired_difference(truth, good, weak)
    assert d["low"] > 0 and d["low"] < d["difference"] < d["high"]
    back = compare.paired_difference(truth, weak, good)
    assert back["difference"] == pytest.approx(-d["difference"]) and back["high"] == pytest.approx(-d["low"])


def test_verdict_words():
    assert compare.verdict(0.01, 0.05, "GNN", "tree") == "GNN is clearly higher"
    assert compare.verdict(-0.05, -0.01, "GNN", "tree") == "tree is clearly higher"
    assert compare.verdict(-0.01, 0.05, "GNN", "tree") == compare.verdict(0.0, 0.05, "GNN", "tree") == "no clear difference"


# ---------------------------------------------------------------- one opening, one line in the log

@pytest.fixture()
def fake_split(monkeypatch, tmp_path):
    """splits.load_split replaced by a counter that behaves like it: reason needed, one line per call."""
    log = tmp_path / "log.md"
    log.write_text("# log\n", encoding="utf-8")

    def load_split(part, unlock_reason=None, **kw):
        if part in splits.LOCKED_PARTS:
            if not (unlock_reason or "").strip():
                raise splits.TestLocked(part)
            with log.open("a", encoding="utf-8") as f:
                f.write(f"- now | {part} | {unlock_reason}\n")
        return {"transactions": pd.DataFrame({"row_id": [1, 2]}), "account_days": pd.DataFrame({"node_id": [1]})}

    monkeypatch.setattr(splits, "load_split", load_split)
    return log


def lines(log):
    return [x for x in log.read_text(encoding="utf-8").splitlines() if x.startswith("- ")]


def test_one_approved_opening_leaves_one_line_per_part(fake_split):
    before = splits.load_split
    with compare.opened_once():
        for _ in range(4):
            got = splits.load_split("test", unlock_reason="made-up reason")
            got["transactions"]["row_id"] = 0  # a reader that changes its copy must not change the next one
        assert splits.load_split("test", unlock_reason="made-up reason")["transactions"]["row_id"].tolist() == [1, 2]
        splits.load_split("stress", unlock_reason="made-up reason")
        splits.load_split("train")
    assert len(lines(fake_split)) == 2 and splits.load_split is before


def test_no_reason_never_opens_even_after_an_approved_read(fake_split):
    with compare.opened_once():
        with pytest.raises(splits.TestLocked):
            splits.load_split("test")
        assert not lines(fake_split)
        splits.load_split("test", unlock_reason="made-up reason")
        with pytest.raises(splits.TestLocked):
            splits.load_split("test", unlock_reason=" ")
    with pytest.raises(splits.TestLocked):
        splits.load_split("test")  # outside the block the ordinary lock is back


# ---------------------------------------------------------------- the script's own refusals

def ready(**change):
    return dict(reason="Zayyan approved on ...", unlock_entries=0, dirty=[], protected=[], models_ok=True,
                rehearsal_ok=True) | change


def test_the_script_opens_nothing_unless_everything_is_ready():
    assert cm.not_ready(**ready()) == []
    for change, word in (({"reason": " "}, "reason"), ({"reason": None}, "reason"), ({"unlock_entries": 1}, "already"),
                         ({"dirty": ["src/x.py"]}, "commit"), ({"protected": ["split changed"]}, "split changed"),
                         ({"models_ok": False}, "sha256"), ({"rehearsal_ok": False}, "rehearsal")):
        got = cm.not_ready(**ready(**change))
        assert len(got) == 1 and word in got[0], change


def test_the_final_step_asks_before_it_opens():
    """In the source of the final step, the readiness check comes before anything is read."""
    import inspect

    code = inspect.getsource(cm.step_final)
    assert 0 < code.index("not_ready(") < code.index("SystemExit") < code.index("opened_once(")
    assert "unlock_reason" not in inspect.getsource(cm.step_rehearse)


def test_rehearsal_must_reproduce_the_recorded_validation_numbers():
    recorded = pd.DataFrame({"run": ["a", "b"], "view": ["all", "all"], "part": "validation", "pr_auc": [0.392898, 0.5]})
    got = pd.DataFrame({"model": ["a", "b"], "view": ["all", "all"], "pr_auc": [0.3928984, 0.5]})
    assert cm.differences(got, recorded, {"a": "a", "b": "b"}) == []
    got.loc[1, "pr_auc"] = 0.501
    assert len(cm.differences(got, recorded, {"a": "a", "b": "b"})) == 1
    assert len(cm.differences(got, recorded, {"a": "a", "b": "missing run"})) == 1


def test_a_value_that_was_never_empty_on_train_gets_the_train_average():
    from mulewatch import features, graph

    transforms = {"mean": dict.fromkeys(features.FEATURES, 1.5), "std": dict.fromkeys(features.FEATURES, 2.0)}
    rows = pd.DataFrame({c: [2.0, 3.0] for c in features.FEATURES}).assign(node_id=[0, 1], day=D1)
    logged = next(c for c in features.FEATURES if c not in graph.NOT_LOGGED and c not in graph.EMPTY_COLUMNS)
    rows.loc[0, ["bank_size_bin", logged, graph.EMPTY_COLUMNS[0]]] = np.nan
    with pytest.raises(ValueError, match="unexpected empty"):
        graph.node_matrix(rows, transforms, 2)
    out, filled = cm.fill_unexpected_empty(rows, transforms)
    assert filled == {"bank_size_bin": 1, logged: 1}  # the column with its own empty flag is left alone
    x = graph.node_matrix(out, transforms, 2)
    for c in ("bank_size_bin", logged):
        assert x[0, graph.NODE_INPUTS.index(c)] == pytest.approx(0, abs=1e-6)  # 0 = the TRAIN average after scaling
    assert rows["bank_size_bin"].isna().sum() == 1  # the trees still get the empty value


def test_a_rule_cutoff_is_never_the_rounded_one_from_the_results_file():
    """results.csv keeps 6 digits. 4/7 stored as 0.571429 leaves out every account tied at exactly 4/7."""
    n = 700
    truth = pd.DataFrame({"node_id": range(n), "day": D1, "label": [1] * 100 + [0] * (n - 100), "is_hub": False})
    score = np.where(np.arange(n) < 100, 4 / 7, 0.1)
    rules = {"r": truth[["node_id", "day"]].assign(score=score)}
    cut = cm.rule_cutoffs(truth, rules)["r"]
    assert cut == 4 / 7 and (score >= cut).sum() == 100  # the tied accounts are all flagged
    assert (score >= round(cut, 6)).sum() == 0  # what the rounded value would do
