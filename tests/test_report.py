"""Tests for the Day 10 reporting breakdowns (src/mulewatch/report.py). Answers worked out by hand.

Pattern type and payment format are REPORTING tags: report.py reads them, a model never does
(tests/test_model.py checks that scores ignore them).
"""

from pathlib import Path

import pandas as pd
import pytest

from mulewatch import db, labels, metrics, report, splits
from test_splits import CUTS, HEADER, row

D3 = pd.Timestamp("2022-09-03")


def cheque(*args, **kw):
    return row(*args, **kw).replace(",ACH,", ",Cheque,")


A1 = row("2022/09/01 10:00", "01", "A", "02", "B", 1)
A2 = row("2022/09/01 11:00", "02", "B", "03", "C", 1)
A3 = row("2022/09/03 09:00", "03", "C", "04", "D", 1)       # CYCLE continues on Sep 3 (validation), ACH
U1 = cheque("2022/09/03 10:00", "03", "C", "05", "E", 1)   # unlisted, Cheque: C now has 2 types, 2 formats
N1 = row("2022/09/03 11:00", "06", "X", "07", "Y", 0)
B1 = row("2022/09/04 08:00", "08", "F", "09", "G", 1)       # FAN-OUT in test: must never be read
B2 = row("2022/09/04 09:00", "09", "G", "10", "H", 1)
ROWS = [A1, A2, A3, U1, N1, B1, B2]
PATTERNS = ("BEGIN LAUNDERING ATTEMPT - CYCLE:  Max 3 hops\n" + "\n".join([A1, A2, A3]) +
            "\nEND LAUNDERING ATTEMPT - CYCLE\nBEGIN LAUNDERING ATTEMPT - FAN-OUT:  x\n" +
            "\n".join([B1, B2]) + "\nEND LAUNDERING ATTEMPT - FAN-OUT\n")


@pytest.fixture
def built(tmp_path):
    (tmp_path / "t.csv").write_text(HEADER + "\n".join(ROWS) + "\n", encoding="utf-8")
    (tmp_path / "p.txt").write_text(PATTERNS, encoding="utf-8")
    con = db.connect(":memory:")
    db.load_transactions(con, tmp_path / "t.csv")
    labels.build_labels(con, tmp_path / "p.txt")
    splits.build_splits(con, tmp_path / "p.txt", **CUTS)
    splits.save_splits(con, tmp_path / "s")
    splits.write_manifest(con, tmp_path / "s.json")
    files = dict(out_dir=tmp_path / "s", manifest_path=tmp_path / "s.json", log_path=tmp_path / "log.md")
    ids = dict(con.execute("SELECT account, node_id FROM accounts").fetchall())
    return con, files, ids


def test_positive_tags_by_hand(built):
    con, files, ids = built
    tags = report.positive_tags(con, "validation", **files)
    got = {(k, t, f) for k, t, f in zip(tags["node_id"].map({v: k for k, v in ids.items()}), tags["typology"], tags["payment_format"])}
    # C sent the CYCLE transfer (ACH) and the unlisted one (Cheque); D and E each received one
    assert got == {("C", "CYCLE", "ACH"), ("C", "UNLISTED", "Cheque"), ("D", "CYCLE", "ACH"), ("E", "UNLISTED", "Cheque")}
    assert (tags["day"] == D3).all()
    assert "F" not in set(tags["node_id"].map({v: k for k, v in ids.items()}))  # test days never read


def test_positive_tags_refuse_the_locked_test(built):
    con, files, _ = built
    with pytest.raises(splits.TestLocked):
        report.positive_tags(con, "test", **files)


# A scored frame by hand: day 1 has 4 accounts, day 2 has 3.
D1, D2 = pd.Timestamp("2022-09-07"), pd.Timestamp("2022-09-08")
FRAME = pd.DataFrame({
    "node_id": [1, 2, 3, 4, 1, 2, 3],
    "day": [D1, D1, D1, D1, D2, D2, D2],
    "label": [1, 1, 0, 0, 0, 1, 1],
    "is_hub": [True, False, False, False, True, False, False],
    "listed": [True, False, False, False, False, True, False],
    "score": [9.0, 5.0, 7.0, 1.0, 9.0, 8.0, 2.0]})


def test_on_list_shares_tied_places():
    frame = FRAME.assign(score=[5.0, 5.0, 5.0, 1.0, 9.0, 8.0, 2.0])
    # day 1, K=2: three accounts tied for 2 places -> 2/3 each; day 2: the top 2
    assert report.on_list(frame, 2).round(4).tolist() == [0.6667, 0.6667, 0.6667, 0, 1, 1, 0]


def test_found_by_counts_a_row_under_every_group_it_touches():
    tags = pd.DataFrame({"node_id": [1, 1, 2, 2, 3], "day": [D1, D1, D1, D2, D2],
                         "typology": ["CYCLE", "UNLISTED", "UNLISTED", "STACK", "UNLISTED"]})
    t = report.found_by(FRAME, tags, "typology", ks=(1, 2)).set_index("typology")
    # K=1 lists: day 1 -> account 1, day 2 -> account 1 (negative). K=2: day 1 -> 1 and 3, day 2 -> 1 and 2
    assert t.loc["CYCLE", "positives"] == 1 and t.loc["CYCLE", "found_1"] == 1
    assert t.loc["UNLISTED", "positives"] == 3 and t.loc["UNLISTED", "found_2"] == 1  # (1, D1) only
    assert t.loc["UNLISTED", "share_2"] == pytest.approx(1 / 3)
    assert t.loc["STACK", "found_1"] == 0 and t.loc["STACK", "found_2"] == 1


def test_found_by_ignores_tags_of_negative_rows():
    tags = pd.DataFrame({"node_id": [3], "day": [D1], "typology": ["CYCLE"]})  # account 3 is negative on D1
    assert report.found_by(FRAME, tags, "typology", ks=(1,)).empty


def test_budget_curve_by_hand():
    c = report.budget_curve(FRAME, ks=(1, 2), known={1}).set_index(["view", "k"])
    # all, K=1: day 1 -> account 1 (hit), day 2 -> account 1 (miss): 1 hit of 4 positives, 2 alerts
    assert c.loc[("all", 1), "hits"] == 1 and c.loc[("all", 1), "precision"] == 0.5
    assert c.loc[("all", 1), "recall"] == 0.25 and c.loc[("all", 1), "ceiling"] == 0.5
    # no hubs, K=1: day 1 -> account 3 (miss), day 2 -> account 2 (hit)
    assert c.loc[("no hubs", 1), "hits"] == 1 and c.loc[("no hubs", 1), "positives"] == 3
    # listed positives: (1, D1) and (2, D2). K=1 with hubs finds (1, D1) only
    assert c.loc[("all", 1), "recall_listed"] == 0.5 and c.loc[("all", 1), "recall_unlisted"] == 0
    # day 2, K=2: account 1 (score 9, negative) and account 2 (score 8, positive): 1 of 2 positives
    assert c.loc[("2022-09-08", 2), "hits"] == 1 and c.loc[("2022-09-08", 2), "recall"] == 0.5
    # new accounts: account 1 is known, so its rows leave; day 1 -> account 3, day 2 -> account 2
    assert c.loc[("new accounts", 1), "hits"] == 1 and c.loc[("new accounts", 1), "positives"] == 3
    assert ("known positives", 1) in c.index and c.loc[("known positives", 1), "recall"] == 1


def test_budget_curve_matches_metrics_evaluate():
    c = report.budget_curve(FRAME, ks=(1, 2)).set_index(["view", "k"])
    truth = FRAME.drop(columns="score").assign(continuing=False)
    e = metrics.evaluate(truth, FRAME[["node_id", "day", "score"]], ks=(1, 2), draws=0).set_index("view")
    for view in ["all", "no hubs", "2022-09-07", "2022-09-08"]:
        for k in (1, 2):
            assert c.loc[(view, k), "hits"] == pytest.approx(e.loc[view, f"hits_{k}"])
            assert c.loc[(view, k), "ceiling"] == pytest.approx(e.loc[view, f"ceiling_{k}"])


def test_breakdowns_have_the_day_10_views_and_agree_with_the_single_functions():
    """Day 15: one call gives the three tables of any scorer, with the same views as the tree's files."""
    tags = pd.DataFrame({"node_id": [1, 2], "day": [D1, D2], "typology": ["CYCLE", "UNLISTED"],
                         "payment_format": ["ACH", "Cheque"]})
    out = report.breakdowns(FRAME, tags, known={1})
    saved = pd.read_csv(Path(__file__).resolve().parents[1] / "docs" / "results" / "pattern_breakdown.csv")
    assert set(out) == {"pattern_breakdown", "format_breakdown", "budget_curve"}
    assert list(out["pattern_breakdown"].columns) == list(saved.columns)
    assert set(out["pattern_breakdown"]["view"]) <= set(saved["view"])
    alone = report.found_by(FRAME, tags, "typology", ks=report.CURVE_KS)
    got = out["pattern_breakdown"].query("view == 'all'").drop(columns="view").reset_index(drop=True)
    pd.testing.assert_frame_equal(got, alone)
    new = out["pattern_breakdown"].query("view == 'new accounts'")
    assert "CYCLE" not in set(new["typology"])  # account 1 is known, so its pattern leaves the new view
    pd.testing.assert_frame_equal(out["budget_curve"], report.budget_curve(FRAME, known={1}))
