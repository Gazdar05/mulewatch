"""Release 2, steps 3 and 5: the four development checks, ring-based ranges and the 66 partner columns."""

import re

import numpy as np
import pandas as pd
import pytest

from mulewatch import compare, db, features, folds, graph, metrics, partners, rings

D = pd.Timestamp("2022-09-05")


# ---------- days

@pytest.mark.parametrize("day", ["2022-09-09", "2022-09-10", "2022-09-11", "2022-09-18", "2022-09-04"])
def test_closed_and_unsuitable_days_are_refused(day):
    with pytest.raises(folds.ClosedDay):
        folds.check_day(day)


def test_learning_rows_end_before_the_check_day_and_leave_hubs_out():
    days = pd.date_range("2022-09-03", "2022-09-05")
    rows = pd.DataFrame([(n, d) for d in days for n in (1, 2, 3)], columns=["node_id", "day"])
    truth = rows.assign(label=1, is_hub=False)
    f = folds.Fold(D, rows, truth, pd.DataFrame(), hubs={3})
    assert f.learn_rows()["day"].max() < D and set(f.learn_rows()["node_id"]) == {1, 2}
    assert set(f.check_rows()["node_id"]) == {1, 2, 3} and "label" not in f.check_rows()


def edges(rows):
    """rows: (src, dst, day in September, usd, format)."""
    return pd.DataFrame([(i, a, b, (d - 1) * 1440 + 60, u, f, int(a == b)) for i, (a, b, d, u, f) in enumerate(rows)],
                        columns=list(graph.EDGE_COLUMNS))


def test_hubs_come_from_earlier_days_only():
    past = [(7, 100 + i, 4, 1.0, "Cash") for i in range(201)]
    today = [(8, 100 + i, 5, 1.0, "Cash") for i in range(500)]
    own = [(9, 9, 4, 1.0, "Cash")] * 300  # self-transfers do not make a hub
    e = edges(past + today + own)
    assert folds.find_hubs(e, D) == {7}
    assert folds.find_hubs(e, D + pd.Timedelta(days=1)) == {7, 8}


# ---------- rings and ranges

def links(rows):
    return pd.DataFrame(rows, columns=["from_node", "to_node", "attempt_id"])


def test_rings_join_attempts_and_unlisted_pairs_but_not_through_a_hub():
    r = rings.ring_ids([1, 2, 3, 4, 5, 6, 7, 8, 9], links([(1, 2, 0), (2, 3, 1), (4, 5, -1), (9, 6, -1), (9, 7, -1)]), hubs={9})
    assert r[1] == r[2] == r[3] and r[4] == r[5] != r[1]
    assert len({r[6], r[7], r[8], r[9], r[4], r[1]}) == 6
    planted = rings.ring_ids([6, 7], links([(9, 6, -1), (9, 7, -1)]))  # without the hub rule they would be one ring
    assert planted[6] == planted[7]


def test_redrawing_rings_widens_the_range_and_the_default_is_unchanged():
    rng = np.random.default_rng(0)
    n = 4000
    f = pd.DataFrame({"node_id": np.arange(n), "day": D, "label": 0, "score": rng.normal(size=n), "ring": np.arange(n)})
    f.loc[:199, "label"] = 1
    f.loc[:199, "ring"] = np.arange(200) // 20  # 10 rings of 20
    f.loc[:199, "score"] += 1 + 2 * rng.normal(size=10)[np.arange(200) // 20]  # a whole ring is easy or hard
    by_account, by_ring = (metrics.bootstrap_draws(f, unit=u)["pr_auc"] for u in ("node_id", "ring"))
    assert by_ring.std() > 1.5 * by_account.std()
    np.testing.assert_array_equal(by_account, metrics.bootstrap_draws(f)["pr_auc"])
    truth, s = f.drop(columns="score"), f[["node_id", "day", "score"]]
    d = compare.paired_difference(truth, s, s, unit="ring")
    assert d["difference"] == d["low"] == d["high"] == 0


def test_the_daily_difference_averages_days_and_seeds_and_uses_one_draw_for_both():
    rng = np.random.default_rng(1)
    days = [D, D + pd.Timedelta(days=1)]
    t = pd.DataFrame([(n, d) for d in days for n in range(1000)], columns=["node_id", "day"])
    t["label"], t["ring"] = (t["node_id"] < 60).astype(int), np.where(t["node_id"] < 60, t["node_id"] // 6, t["node_id"])
    make = lambda lift: t[["node_id", "day"]].assign(score=rng.normal(size=len(t)) + lift * t["label"])
    good, bad = [make(2.0), make(2.0)], [make(1.0), make(1.0)]
    r = compare.daily_difference(t, good, bad, draws=50).set_index("day")
    one = lambda f, d: metrics.pr_auc(t.loc[t.day == d, "label"], f.loc[t.day == d, "score"])
    want = [np.mean([one(f, d) for f in good]) - np.mean([one(f, d) for f in bad]) for d in days]
    np.testing.assert_allclose(r["difference"], [*want, np.mean(want)])
    assert (r["low"] < r["difference"]).all() and (r["difference"] < r["high"]).all() and r.loc["all days", "low"] > 0
    same = compare.daily_difference(t, good, [g.sample(frac=1, random_state=0) for g in good], draws=20)
    assert (same[["difference", "low", "high"]] == 0).all().all()  # row order does not matter


def test_the_scaled_budget_follows_the_number_of_active_accounts():
    assert [folds.scaled_budget(n, 5) for n in (200_000, 800_000, 10)] == [100, 400, 1]


# ---------- the 66 partner columns

def rows_of(day, **by_node):
    base = {c: 0.0 for c in features.FEATURES}
    return pd.DataFrame([{"node_id": int(n[1:]), "day": pd.Timestamp(day)} | base | v for n, v in by_node.items()])


def built(e, own, day=D):
    return partners.build(db.connect(":memory:"), graph.window_edges(e, day), own, day).set_index("node_id")


E = edges([(1, 2, 3, 10.0, "ACH"), (1, 2, 5, 30.0, "Cash"), (3, 2, 4, 50.0, "ACH"), (4, 2, 5, 5.0, "Cash"),
           (2, 5, 5, 7.0, "ACH"), (2, 2, 5, 999.0, "ACH")])
OWN = rows_of(D, n1={"ach_share": 0.5, "usd_in": 100.0}, n2={"ach_share": 0.9}, n4={"ach_share": 0.1, "usd_in": 20.0}, n5={"usd_in": 7.0})


def test_partner_columns_by_hand():
    a = built(E, OWN).loc[2]
    assert a["payer_link_count"] == 3 and a["payer_link_active_share"] == pytest.approx(2 / 3)  # 3 is not active on D
    assert a["payer_link_transfers"] == pytest.approx(4 / 3) and a["payer_link_max_usd_ach"] == 50
    assert a["payer_link_ach_share"] == pytest.approx((0.5 + 1 + 0) / 3)
    assert a["payer_mean_ach_share"] == pytest.approx(0.3) and a["payer_max_usd_in"] == 100
    assert a["payee_link_count"] == 1 and a["payee_max_usd_in"] == 7  # the self-transfer is not a partner


def test_there_are_66_columns_in_5_groups_and_all_are_documented():
    assert len(partners.COLUMNS) == len(set(partners.COLUMNS)) == 66
    assert {g: len(c) for g, c in partners.GROUPS.items()} == {"link": 10, "activity": 20, "ach": 20, "money": 8, "habits": 8}
    doc = (db.SQL_DIR.parents[2] / "docs" / "partner_columns.md").read_text(encoding="utf-8")
    assert re.findall(r"^\| \d+ \| `(\w+)` \|", doc, re.M) == list(partners.COLUMNS)


def test_no_label_id_tag_or_date_is_a_source_or_a_column():
    sql = "\n".join(l.split("--")[0] for l in db.read_sql("partner_columns").splitlines()).lower()
    banned = ("label", "launder", "typology", "attempt", "hub", "bank", "account", "listed", "ring", "day,", "currency")
    assert not [w for w in banned if w in sql]
    assert set(partners.OWN_COLUMNS) <= set(features.FEATURES)
    assert not [c for c in partners.COLUMNS if re.search(r"(_id$|label|launder|hub|bank|date|_day$|ring|typology)", c)]


def test_renaming_every_account_changes_no_value():
    a = built(E, OWN)
    new = {n: 1000 - 7 * n for n in range(1, 6)}
    b = built(E.assign(src=E["src"].map(new), dst=E["dst"].map(new)), OWN.assign(node_id=OWN["node_id"].map(new)))
    pd.testing.assert_frame_equal(a, b.rename(index={v: k for k, v in new.items()}).sort_index(), check_names=False)


def test_later_transfers_change_nothing():
    later = pd.concat([E, edges([(9, 2, 6, 1e6, "ACH"), (2, 9, 7, 1e6, "ACH")])])
    pd.testing.assert_frame_equal(built(E, OWN), built(later, OWN))


def test_planted_later_transfers_and_rows_are_refused():
    con = db.connect(":memory:")
    with pytest.raises(ValueError, match="outside the 3 days"):
        partners.build(con, pd.concat([E, edges([(9, 2, 6, 1.0, "ACH")])]), OWN, D)
    with pytest.raises(ValueError, match="only"):
        partners.build(con, graph.window_edges(E, D), rows_of("2022-09-06", n1={}), D)


def test_labels_beside_the_rows_change_nothing():
    con = db.connect(":memory:")
    win = graph.window_edges(E, D)
    a = partners.build(con, win.assign(is_laundering=0), OWN.assign(label=0, is_hub=False), D)
    b = partners.build(con, win.assign(is_laundering=1), OWN.assign(label=1, is_hub=True), D)
    pd.testing.assert_frame_equal(a, b)
