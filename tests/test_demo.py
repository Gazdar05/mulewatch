"""The demo export (src/mulewatch/demo.py): the service's own numbers, made-up names, nothing that identifies an account."""

import json
import re

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")

from mulewatch import demo, graph, score_store as ss  # noqa: E402

from test_service import toy_store  # noqa: E402

DAY = pd.Timestamp("2022-09-07")
FORMATS = ["ACH", "Cheque", "Wire"]


def store(n=300, seed=1):
    """The toy store with 12-digit-like node ids and money moving on Sep 5-8, so an id in the output is easy to see."""
    s, rng = toy_store(), np.random.default_rng(seed)
    t0 = graph.day_index(DAY) * graph.DAY_MINUTES
    ids = np.arange(1, 9) + 7_654_300
    s.edges = pd.DataFrame({"row_id": range(n), "src": rng.choice(ids, n), "dst": rng.choice(ids, n), "t": t0 - rng.integers(-1440, 4 * 1440, n),
                            "usd": rng.uniform(1, 9e4, n).round(2), "payment_format": rng.choice(FORMATS, n), "self_transfer": 0})
    s.scores = s.scores.assign(node_id=s.scores["node_id"] + 7_654_300)
    more = s.scores[s.scores["day"] == DAY].assign(day=pd.Timestamp("2022-09-08"))
    s.scores = pd.concat([s.scores, more], ignore_index=True)
    f = s.features.reset_index(drop=True).assign(node_id=lambda x: x["node_id"] + 7_654_300)
    f = pd.concat([f, f[f["day"] == DAY].assign(day=pd.Timestamp("2022-09-08"))], ignore_index=True)
    s.features = f.set_index(["day", "node_id"], drop=False).sort_index()
    return s


def test_the_export_equals_the_service():
    s = store()
    out = demo.export(s, 5, exact=True)
    for d in out["days"]:
        for c, a in zip(d["cases"], s.alerts(pd.Timestamp(d["day"]), 5)["alerts"], strict=True):
            e = s.explain(a["node_id"], pd.Timestamp(d["day"]), 5)
            assert (c["gnn_place"], c["tree_place"]) == (a["rank_gnn"], a["rank_tree_v2"])
            assert [r["feature"] for r in c["reasons"]] == [r["feature"] for r in e["reasons"]]
            for side in ("sent", "received"):
                got, want = c["flow"][side], e["evidence"][side]
                assert (got["transfers"], got["partners"], got["usd"]) == (want["transfers"], want["partners"], want["usd_total"])
                total = sum(p["usd"] for p in got["shown"]) + got["others"]["usd"]
                assert total == pytest.approx(want["usd_total"], abs=0.1)


@pytest.mark.parametrize("exact", [True, False])
def test_no_id_no_label_and_only_two_days(exact):
    out = demo.export(store(), 8, exact)
    text = json.dumps(out)
    assert "76543" not in text and [d["day"] for d in out["days"]] == list(ss.VALIDATION_DAYS)
    keys = set(re.findall(r'"([^"]+)":', text))
    assert not [k for k in keys if ss.LABEL_LIKE.search(k)] and "Development days, not a test" in out["note"]


def test_the_public_form_holds_no_exact_total():
    text = json.dumps([d["cases"] for d in demo.export(store(), 8, exact=False)["days"]])
    assert '"value"' not in text
    for c in (c for d in demo.export(store(), 8, exact=False)["days"] for c in d["cases"]):
        for side in c["flow"].values():
            assert all(isinstance(side[k], str) for k in ("usd", "transfers", "partners"))
            assert all(isinstance(p[k], str) for p in side["shown"] for k in ("usd", "transfers"))


def test_every_number_has_one_band():
    c, u = demo.COUNT_STEPS, demo.USD_STEPS
    assert [demo.band(x, c) for x in (0, 1, 2, 4, 5, 99, 1000, 5000)] == ["0", "1", "2-4", "2-4", "5-9", "50-99", "1,000+", "1,000+"]
    assert [demo.band(x, u) for x in (0, .5, 99.99, 100, 2e7)] == ["0", "0-100", "0-100", "100-1,000", "10,000,000+"]


def test_a_partner_on_both_sides_has_one_name_and_older_transfers_are_left_out():
    s = store()
    node = 7_654_301
    f = demo.flows(s.edges, node, DAY)
    lo, hi = (graph.day_index(DAY) - 2) * graph.DAY_MINUTES, (graph.day_index(DAY) + 1) * graph.DAY_MINUTES
    e = s.edges[(s.edges["t"] >= lo) & (s.edges["t"] < hi) & (s.edges["src"] == node) & (s.edges["dst"] != node)]
    assert f["sent"]["transfers"].sum() == len(e) < (s.edges["src"] == node).sum()
    c = demo.case(s, node, DAY, "A01", True)
    names = {side: {p["name"]: p["usd"] for p in c["flow"][side]["shown"]} for side in ("sent", "received")}
    for side, t in f.items():
        for r in t.head(demo.SHOWN_PARTNERS).itertuples():
            other = f["received" if side == "sent" else "sent"]
            both = r.partner in set(other.head(demo.SHOWN_PARTNERS)["partner"])
            name = next(k for k, v in names[side].items() if v == round(r.usd, 2))
            assert (name in names["received" if side == "sent" else "sent"]) == both


def test_linkage_counts_accounts_that_look_the_same():
    t = graph.day_index(DAY) * graph.DAY_MINUTES
    # 1 and 2 both send one small ACH; 3 sends two large ones to different accounts
    e = pd.DataFrame({"row_id": range(4), "src": [1, 2, 3, 3], "dst": [11, 12, 13, 14], "t": t, "usd": [20., 30., 5e4, 5e5],
                      "payment_format": "ACH", "self_transfer": 0})
    got = demo.linkage(e, [1, 2, 3], DAY)
    assert list(got["alike_totals"]) == [2, 2, 1] and list(got["alike_flow"]) == [2, 2, 1]


def test_partners_that_do_not_fit_are_counted(monkeypatch):
    monkeypatch.setattr(demo, "SHOWN_PARTNERS", 2)
    c = demo.case(store(), 7_654_301, DAY, "A01", True)
    for side in c["flow"].values():
        assert len(side["shown"]) == 2 and side["others"]["partners"] == side["partners"] - 2 > 0
        assert sum(p["transfers"] for p in side["shown"]) + side["others"]["transfers"] == side["transfers"]


def test_linkage_agrees_with_comparing_the_banded_pictures_one_by_one():
    s = store(n=120, seed=4)
    rng = np.random.default_rng(5)
    s.edges["src"], s.edges["dst"] = rng.integers(0, 60, 120), rng.integers(0, 60, 120)
    s.edges.loc[::3, "usd"] = 50.0
    look, lo, hi = {}, (graph.day_index(DAY) - 2) * graph.DAY_MINUTES, (graph.day_index(DAY) + 1) * graph.DAY_MINUTES
    e = s.edges[(s.edges["t"] >= lo) & (s.edges["t"] < hi) & (s.edges["src"] != s.edges["dst"])]
    for node in set(e["src"]) | set(e["dst"]):
        f = demo.flows(s.edges, node, DAY)
        total = tuple((demo.band(t["transfers"].sum(), demo.COUNT_STEPS), demo.band(len(t), demo.COUNT_STEPS), demo.band(t["usd"].sum(), demo.USD_STEPS)) for t in f.values())
        look[node] = (total, tuple(tuple(sorted((demo.band(r.transfers, demo.COUNT_STEPS), demo.band(r.usd, demo.USD_STEPS)) for r in t.itertuples())) for t in f.values()))
    got = demo.linkage(s.edges, sorted(look), DAY)
    assert list(got["alike_totals"]) == [sum(v[0] == look[n][0] for v in look.values()) for n in sorted(look)]
    assert list(got["alike_flow"]) == [sum(v == look[n] for v in look.values()) for n in sorted(look)]
    assert got["alike_flow"].max() > 1
