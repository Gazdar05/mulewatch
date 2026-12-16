"""Tests for the Day 5 simple rules, on a small hand-made table (cut days Sep 2/3/4)."""

import pandas as pd
import pytest

from mulewatch import baselines, db, splits
from test_splits import build, row

D3 = pd.Timestamp("2022-09-03")


def cheque(*args, **kw):
    return row(*args, **kw).replace(",ACH,", ",Cheque,")


ROWS = [
    # train: ACH is laundering in 1 of 2 rows, Cheque in 0 of 2
    row("2022/09/01 10:00", "01", "A", "02", "B", 1),
    row("2022/09/02 10:00", "01", "A", "02", "B", 0),
    cheque("2022/09/01 11:00", "03", "C", "04", "D", 0),
    cheque("2022/09/02 11:00", "03", "C", "04", "D", 0),
    # validation (Sep 3): A sends 2 ACH to B and 1 Cheque to C; hub H pays itself once by Cheque
    row("2022/09/03 09:00", "01", "A", "02", "B", 0),
    row("2022/09/03 10:00", "01", "A", "02", "B", 1),
    cheque("2022/09/03 11:00", "01", "A", "03", "C", 0),
    cheque("2022/09/03 12:00", "070", "H", "070", "H", 0),
    # test and stress: every laundering row here is a Cheque, which must not be noticed
    cheque("2022/09/04 09:00", "01", "A", "04", "D", 1),
    cheque("2022/09/05 09:00", "03", "C", "04", "D", 1),
]


class Built:
    def __init__(self, tmp_path, rows=ROWS, name="x"):
        self.con = build(tmp_path, rows, name)
        out, manifest = tmp_path / f"{name}_splits", tmp_path / f"{name}.json"
        splits.save_splits(self.con, out)
        splits.write_manifest(self.con, manifest)
        self.log = tmp_path / f"{name}_log.md"
        self.files = dict(out_dir=out, manifest_path=manifest, log_path=self.log)

    def named(self, frame):
        """Rows by account letter instead of node_id."""
        ids = self.con.execute("SELECT node_id, account FROM accounts").df()
        return frame.merge(ids, on="node_id").set_index("account").sort_index()


@pytest.fixture
def b(tmp_path):
    return Built(tmp_path)


def scores(built, part="validation", **kw):
    return baselines.rule_scores(built.con, part, **built.files, **kw)


def test_risky_format_is_learned_from_train_rows_only(b):
    risk = baselines.format_risk(b.con, **b.files)
    # over ALL rows Cheque would have 2 laundering rows; in train it has none
    assert risk.to_dict("records") == [
        {"payment_format": "ACH", "transfers": 2, "laundering": 1, "rate": 0.5},
        {"payment_format": "Cheque", "transfers": 2, "laundering": 0, "rate": 0.0}]


def test_daily_counts_by_hand(b):
    s = {name: b.named(f)["score"] for name, f in scores(b).items()}
    assert s["transfers today"].to_dict() == {"A": 3, "B": 2, "C": 1, "H": 1}  # self-transfer counts once
    assert s["counterparties today"].to_dict() == {"A": 2, "B": 1, "C": 1, "H": 0}  # H has no other party
    assert s["ACH count"].to_dict() == {"A": 2, "B": 2, "C": 0, "H": 0}
    assert s["ACH share"].to_dict() == pytest.approx({"A": 2 / 3, "B": 1, "C": 0, "H": 0})
    assert s["random"].nunique() == 1


def test_every_rule_scores_exactly_the_rows_of_the_part(b):
    wanted = splits.load_split("validation", **b.files)["account_days"]
    for f in scores(b).values():
        assert list(f.columns) == ["node_id", "day", "score"]
        pd.testing.assert_frame_equal(f[["node_id", "day"]], wanted, check_dtype=False)


def test_hubs_first_is_a_separate_diagnostic(b):
    assert not any("hub" in name for name in scores(b))
    d = baselines.hubs_first_diagnostic(b.con, "validation", **b.files)
    assert b.named(d)["score"].to_dict() == {"A": 0, "B": 0, "C": 0, "H": 1}


def test_truth_frame_has_label_and_reporting_tags(b):
    t = b.named(baselines.truth(b.con, "validation", **b.files))
    assert t["label"].to_dict() == {"A": 1, "B": 1, "C": 0, "H": 0}
    assert t["is_hub"].to_dict() == {"A": False, "B": False, "C": False, "H": True}
    assert {"listed", "continuing"} <= set(t.columns) and (t["day"] == D3).all()


@pytest.mark.parametrize("part", ["test", "stress"])
def test_locked_parts_refuse_without_a_reason(b, part):
    for f in (scores, lambda b, p: baselines.truth(b.con, p, **b.files),
              lambda b, p: baselines.hubs_first_diagnostic(b.con, p, **b.files)):
        with pytest.raises(splits.TestLocked):
            f(b, part)
    assert not b.log.exists()


def test_locked_part_can_be_scored_later_and_is_logged(b):
    s = scores(b, "test", unlock_reason="unit test on fake rows")
    assert b.named(s["transfers today"])["score"].to_dict() == {"A": 1, "D": 1}
    assert "unit test on fake rows" in b.log.read_text(encoding="utf-8")


def test_deleting_later_rows_changes_no_earlier_score(b, tmp_path):
    cut = Built(tmp_path, ROWS[:-2], "cut")  # the future (test and stress) does not exist
    full, short = scores(b), scores(cut)
    assert full.keys() == short.keys()
    for name in full:
        pd.testing.assert_frame_equal(full[name], short[name])


def test_hubs_tags_and_validation_labels_are_never_inputs(b):
    before = scores(b)
    b.con.execute("UPDATE accounts SET is_hub = NOT is_hub")
    b.con.execute("UPDATE transaction_labels SET typology = 'changed', label = 1 - label")
    b.con.execute("UPDATE account_day_labels SET label = 1 - label, touches_listed = 1, pass_through = 1")
    b.con.execute("UPDATE transactions SET is_laundering = 1 - is_laundering WHERE ts >= '2022-09-03'")
    after = scores(b)
    for name in before:
        pd.testing.assert_frame_equal(before[name], after[name])
