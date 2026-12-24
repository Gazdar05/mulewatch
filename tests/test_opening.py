"""The one scoring run of the test days (src/mulewatch/opening.py), on the made-up file of test_sealed.py."""

import numpy as np
import pandas as pd
import pytest
from test_sealed import PLAN, files, loaded, read  # noqa: F401  (fixtures)

from mulewatch import db, opening, rings, sealed


def opened_plan(tmp_path, plan=PLAN):
    log = tmp_path / "log.md"
    log.write_text("- 2022-01-01 | approved\n", encoding="utf-8")
    return sealed.Plan(plan.learn, plan.setup, plan.test, opening_log=str(log))


def fresh(files, plan=PLAN):  # noqa: F811
    con = db.connect(":memory:")
    sealed.load(con, files / "t.csv", files / "p.txt", plan)
    sealed.learn_constants(con, plan)
    return con


def test_nothing_is_opened_without_a_logged_yes(files):  # noqa: F811
    con = fresh(files)
    with pytest.raises(sealed.Sealed):
        opening.unseal(con, files / "t.csv", files / "p.txt", PLAN)
    assert con.execute("SELECT count(label) FROM transaction_labels WHERE ts >= '2022-09-06'").fetchone()[0] == 0


def test_opened_days_equal_a_database_that_was_never_sealed(files, tmp_path):  # noqa: F811
    plan, con = opened_plan(tmp_path), fresh(files)
    n = opening.unseal(con, files / "t.csv", files / "p.txt", plan)
    never = sealed.Plan(PLAN.learn, ("2022-09-05", "2022-09-07"), ("2022-09-08", "2022-09-08"))
    other = fresh(files, never)
    assert n == con.execute("SELECT count(*) FROM transactions WHERE ts >= '2022-09-06'").fetchone()[0] > 0
    for day in plan.days("test"):
        sealed.build_day(con, day, plan, tmp_path / "opened")
        sealed.build_day(other, day, never, tmp_path / "never")
        for what in ("rows", "edges", "truth"):
            pd.testing.assert_frame_equal(read(tmp_path / "opened", what, day), read(tmp_path / "never", what, day))
        assert read(tmp_path / "opened", "truth", day)["label"].sum() > 0
    links = [rings.laundering_links(c, files / "p.txt", until=plan.end) for c in (con, other)]
    pd.testing.assert_frame_equal(*links)
    # the database itself still holds no test label
    con.execute("DROP VIEW temp.transactions; DROP VIEW temp.transaction_labels")
    sealed.check_sealed(con, PLAN)


def test_labels_already_in_the_database_are_not_used_for_the_opened_days(files, tmp_path):  # noqa: F811
    """What makes the rehearsal on set-up days honest."""
    con = fresh(files)
    con.execute("UPDATE transactions SET is_laundering = 1 WHERE ts >= '2022-09-06'")
    con.execute("UPDATE transaction_labels SET label = 1, typology = 'WRONG' WHERE ts >= '2022-09-06'")
    opening.unseal(con, files / "t.csv", files / "p.txt", opened_plan(tmp_path))
    raw = pd.read_csv(files / "t.csv")
    raw = raw[raw["Timestamp"].str[:10].isin(["2022/09/06", "2022/09/07"])]
    got = con.execute("SELECT sum(label), count(*) FILTER (typology = 'WRONG') FROM transaction_labels WHERE ts >= '2022-09-06'").fetchone()
    assert got == (raw["Is Laundering"].sum(), 0)


def test_a_file_in_another_order_is_refused(files, tmp_path):  # noqa: F811
    lines = (files / "t.csv").read_text(encoding="utf-8").splitlines()
    (tmp_path / "t.csv").write_text("\n".join([lines[0], *lines[:0:-1]]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="do not fit"):
        opening.unseal(fresh(files), tmp_path / "t.csv", files / "p.txt", opened_plan(tmp_path))


D1, D2 = pd.Timestamp("2022-09-06"), pd.Timestamp("2022-09-07")


def toy():
    truth = pd.DataFrame({"node_id": [1, 2, 3, 4, 1, 5, 6, 9], "day": [D1] * 4 + [D2] * 4, "label": [1, 1, 0, 0, 1, 1, 0, 1],
                          "listed": [True, True, False, False, True, True, False, False]})
    links = pd.DataFrame({"day": [D1, D2, D2], "from_node": [1, 1, 9], "to_node": [2, 5, 6], "attempt_id": [7, 7, -1],
                          "started": [D1, D1, pd.NaT]})
    return truth, links


def test_a_ring_active_on_two_days_is_one_ring_and_under_way_on_the_second():
    truth, links = toy()
    t = opening.tag_truth(truth, links, hubs=[9]).set_index(["node_id", "day"])
    assert len({t.loc[k, "ring"] for k in [(1, D1), (2, D1), (1, D2), (5, D2)]}) == 1
    assert t["ring"].nunique() == 5  # the ring, and 3, 4, 6 and the hub 9 alone
    assert list(t.index[t["under_way"]]) == [(1, D2), (5, D2)] and list(t.index[t["is_hub"]]) == [(9, D2)]


def test_empty_labels_are_refused():
    truth, links = toy()
    with pytest.raises(sealed.Sealed):
        opening.tag_truth(truth.assign(label=np.nan), links, [])


def test_the_report_agrees_with_plain_counting_and_the_ranges_with_compare():
    rng = np.random.default_rng(0)
    n = 400
    truth = pd.DataFrame({"node_id": np.tile(np.arange(n), 2), "day": [D1] * n + [D2] * n, "label": (rng.random(2 * n) < 0.1).astype(int),
                          "listed": rng.random(2 * n) < 0.5, "is_hub": False, "under_way": rng.random(2 * n) < 0.5, "ring": np.tile(np.arange(n), 2)})
    frame = lambda k: truth[["node_id", "day"]].assign(score=truth["label"] * k + rng.random(2 * n))
    scores = {r: {s: frame(k) for s in (0, 1)} for r, k in (("tree", .2), ("partner", .5), ("gnn", .3))}
    out = opening.report(truth, scores, {r: {0: 0.9, 1: 0.8} for r in scores}, draws=20)
    row = out["runs"].query("recipe == 'gnn' and seed == 1 and day == '2022-09-07'").iloc[0]
    f = truth.assign(score=scores["gnn"][1]["score"]).query("day == @D2")
    flagged = f["score"] >= 0.8
    assert row["f1"] == pytest.approx(2 * f["label"][flagged].sum() / (flagged.sum() + f["label"].sum()))
    top = f.nlargest(100, "score")
    assert row["precision_100"] == pytest.approx(top["label"].mean())
    new = f[(f["label"] == 1) & ~f["under_way"]]
    assert row["recall_100_new"] == pytest.approx(new.index.isin(top.index).mean()) and row["positives_new"] == len(new)
    assert len(out["runs"]) == 12
    r = out["ranges"].set_index(["recipe", "day"])["pr_auc"]
    d = out["differences"].set_index(["pair", "day"])["difference"]
    assert d["gnn minus tree", "all days"] == pytest.approx(r["gnn", "all days"] - r["tree", "all days"])
    assert r["gnn", "2022-09-07"] == pytest.approx(out["runs"].query("recipe == 'gnn' and day == '2022-09-07'")["pr_auc"].mean())
    with pytest.raises(ValueError):
        opening.report(truth, scores, {r: {0: 0.9} for r in scores}, draws=2)


def test_headline_rule():
    d = lambda days, low, high: pd.DataFrame({"day": [*"abcde", "all days"], "difference": [*days, np.mean(days)], "low": [0] * 5 + [low], "high": [0] * 5 + [high]})
    win, close, lose, three = d([1] * 4 + [-1], .1, 1), d([1] * 5, -.1, 1), d([-1] * 5, -1, -.1), d([1] * 3 + [-1] * 2, .1, 1)
    rule = lambda pt, gp, gt: opening.headline({("partner", "tree"): pt, ("gnn", "partner"): gp, ("gnn", "tree"): gt})
    assert rule(win, win, win)["headline"] == "gnn"
    assert rule(win, close, win) == {"tree_candidate": "partner", "headline": "partner", "wording": "no clear difference"}
    assert rule(win, lose, win)["wording"] == "the tree is clearly higher"
    assert rule(win, three, win)["headline"] == "partner"  # 3 of 5 days is not enough
    assert rule(three, win, close) == {"tree_candidate": "tree", "headline": "tree", "wording": "no clear difference"}  # must beat both
    assert rule(close, win, win)["headline"] == "gnn"


def test_a_score_equal_to_the_cut_off_is_flagged():
    truth = pd.DataFrame({"node_id": [1, 2, 3], "day": [D1] * 3, "label": [1, 1, 0], "listed": True, "is_hub": False, "under_way": False})
    m = opening.day_report(truth, truth[["node_id", "day"]].assign(score=[3.0, 2.0, 1.0]), cutoff=2.0)
    assert m["flagged_at_cutoff"] == 2 and m["f1"] == 1.0


def test_opening_one_test_leaves_a_later_sealed_block_closed(files, tmp_path):  # noqa: F811
    """HI-Large holds two sealed tests in one database. Opening the first must not show one label of the gaps or the second."""
    log = tmp_path / "log.md"
    log.write_text("- 2022-01-01 | approved\n", encoding="utf-8")
    plan = sealed.Plan(("2022-09-03", "2022-09-04"), ("2022-09-05", "2022-09-04"), ("2022-09-06", "2022-09-06"), opening_log=str(log),
                       seal="2022-09-05", loaded_until="2022-09-08")
    con = fresh(files, plan)
    n = opening.unseal(con, files / "t.csv", files / "p.txt", plan)
    assert con.execute("SELECT count(label) FROM transaction_labels WHERE ts >= '2022-09-06' AND ts < '2022-09-07'").fetchall()[0][0] == n > 0
    raw = con.execute("SELECT count(is_laundering) FROM transactions WHERE ts >= '2022-09-07' OR (ts >= '2022-09-05' AND ts < '2022-09-06')").fetchall()[0][0]
    late = con.execute("SELECT count(label) + count(typology), count(*) FROM transaction_labels WHERE ts >= '2022-09-07' OR (ts >= '2022-09-05' AND ts < '2022-09-06')").fetchall()[0]
    assert raw == 0 and late[0] == 0 and late[1] > 0
    assert con.execute("SELECT max(ts) FROM opened_rows").fetchall()[0][0] < pd.Timestamp("2022-09-07")
    assert rings.laundering_links(con, files / "p.txt", until=plan.test_end)["day"].max() <= pd.Timestamp("2022-09-06")
