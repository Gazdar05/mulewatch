"""The demo export (src/mulewatch/demo.py): the service's own numbers, made-up names, nothing that identifies an account."""

import json
import re
from pathlib import Path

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


# ---------- the model comparison for "How it works": saved results only

ROOT = Path(__file__).resolve().parents[1]


def small_root(tmp_path, *leave_out):
    (tmp_path / "docs" / "results").mkdir(parents=True)
    for name in demo.RESULT_FILES:
        source = ROOT / "docs" / "results" / name
        if source.exists() and name not in leave_out:
            (tmp_path / "docs" / "results" / name).write_bytes(source.read_bytes())
    return tmp_path


def test_release_1_numbers_are_the_saved_ones():
    out = demo.results(ROOT)["release_1_test"]
    assert [(m["model"], round(m["pr_auc"], 3), m["pr_auc_by_day"]["2022-09-09"]) for m in out["models"]] == [
        ("GNN", 0.403, 0.337628), ("tree v2", 0.368, 0.272644), ("tree v1", 0.283, 0.180904)]
    assert out["investigator_v1"] == {"right": 16, "of": 20} and "setup fault" in out["note"]


def test_what_is_not_measured_says_pending_and_never_a_number(tmp_path):
    out = demo.results(small_root(tmp_path, "hi_medium_setup_ranges.csv", "hi_medium_shuffled_gnn.csv", "hi_medium_test_ranges.csv"))
    assert out["release_2_setup"] == out["release_2_test"] == "pending"
    checks = {c["check"]: c for c in out["leak_checks"]}
    assert checks["shuffled labels, GNN"]["outcome"] == "pending"


def test_a_failed_check_is_shown_as_failed(tmp_path):
    checks = {c["check"]: c for c in demo.results(ROOT)["leak_checks"]}
    tree = checks["shuffled labels, trees"]
    assert tree["outcome"] == "FAILED" and tree["value"] == pytest.approx(0.01111, abs=1e-5) and tree["line"] == pytest.approx(0.01077, abs=1e-5)
    assert checks["highest single column"]["outcome"] == "passed" and checks["highest single column"]["value"] == pytest.approx(0.0470487)


def test_setup_scores_are_labelled_as_not_final(tmp_path):
    root = small_root(tmp_path, "hi_medium_setup_ranges.csv", "hi_medium_test_ranges.csv")
    pd.DataFrame([{"day": d, "pr_auc": 0.5, "low": 0.4, "high": 0.6, "recipe": r} for r in ("tree", "partner", "gnn") for d in ("2022-09-09", "all days")]
                 ).to_csv(root / "docs" / "results" / "hi_medium_setup_ranges.csv", index=False)
    out = demo.results(root)["release_2_setup"]
    assert "not a final result" in out["note"] and out["models"][2] == {"model": "gnn", "pr_auc": 0.5, "low": 0.4, "high": 0.6, "pr_auc_by_day": {"2022-09-09": 0.5}}


def test_a_shuffled_run_as_good_as_a_real_one_fails_even_under_the_line(tmp_path):
    root = small_root(tmp_path, "hi_medium_shuffled_gnn.csv")
    f = root / "docs" / "results"
    pd.DataFrame({"recipe": "gnn", "seed": [0, 1, 2], "day": "2022-09-11", "length": 20, "pr_auc": [0.004, 0.009, 0.004], "base_rate": 0.005}).to_csv(f / "hi_medium_shuffled_gnn.csv", index=False)
    for real, want in ((0.008, "FAILED"), (0.6, "passed")):
        pd.DataFrame({"recipe": ["gnn", "partner"], "seed": 0, "length": [20, 150], "day": "2022-09-11", "pr_auc": [real, 0.6]}).to_csv(f / "hi_medium_setup_runs.csv", index=False)
        assert {c["check"]: c["outcome"] for c in demo.results(root)["leak_checks"]}["shuffled labels, GNN"] == want


def test_a_single_column_above_its_line_is_shown_as_failed(tmp_path):
    root = small_root(tmp_path)
    pd.DataFrame({"day": "2022-09-09", "column": ["a", "b"], "best": [0.02, 0.11], "base_rate": 0.002}).to_csv(
        root / "docs" / "results" / "hi_medium_single_columns.csv", index=False)
    assert demo.results(root)["leak_checks"][0]["outcome"] == "FAILED"


def test_the_real_score_beside_a_shuffled_check_has_the_same_training_length():
    root = Path(__file__).resolve().parents[1]
    checks = {c["check"]: c for c in demo.results(root)["leak_checks"]}
    for name, recipe, file in (("trees", "partner", "hi_medium_shuffled.csv"), ("GNN", "gnn", "hi_medium_shuffled_gnn.csv")):
        s, r = pd.read_csv(root / "docs/results" / file), pd.read_csv(root / "docs/results/hi_medium_setup_runs.csv")
        same = r[(r["recipe"] == recipe) & (r["length"] == (s["length"].iloc[0] if "length" in s else 150)) & (r["day"] == s["day"].iloc[0])]
        assert len(same) == 3 and checks[f"shuffled labels, {name}"]["lowest_real"] == same["pr_auc"].min()


# ---------- the data file for a public demo: real totals, invented accounts

def test_the_demo_file_needs_no_data_folder_and_its_totals_are_the_saved_ones():
    out = demo.site(ROOT)
    t = out["real_totals"]["release_2_test"]
    runs = pd.read_csv(ROOT / "docs/results/hi_medium_test_runs.csv").groupby("recipe").mean(numeric_only=True)
    assert out["real_totals"]["headline"] == {"model": "partner", "wording": "the tree is clearly higher"}
    for m in t["models"]:
        r = runs.loc[m["model"]]
        assert m["f1"] == pytest.approx(r["f1"]) and m["budgets"]["50 per 10,000 accounts"] == {"precision": pytest.approx(r["precision_50_per_10k"]), "recall": pytest.approx(r["recall_50_per_10k"])}
        assert set(m["pr_auc_by_day"]) == {f"2022-09-{d}" for d in range(12, 17)}
    found = {m["model"]: m["found_at_50_per_10k"] for m in t["models"]}["partner"]
    assert [round(found[k], 3) for k in ("ring already running", "ring new that day", "no named pattern")] == [0.913, 0.863, 0.086]
    assert out["real_totals"]["investigator_v2"] == {"outside_questions": {"right": 15, "of": 20}, "own_questions": {"right": 54, "of": 60}}
    pair = {d["pair"]: d for d in t["differences"]}["gnn minus partner"]
    assert pair["high"] < 0


def test_the_demo_file_is_made_from_the_result_files_only(tmp_path):
    root = small_root(tmp_path)  # no data/, no models/
    assert demo.site(root) == demo.site(ROOT)


def test_every_invented_account_says_so_and_adds_up():
    part = demo.site(ROOT)["made_up_examples"]
    assert "invented" in part["note"] and len(part["cases"]) >= 4
    for c in part["cases"]:
        assert c["made_up"] is True and c["name"].startswith("Example")
        for side in ("received", "sent"):
            f = c["flow"][side]
            assert sum(p["usd"] for p in f["shown"]) == f["usd"] and sum(p["transfers"] for p in f["shown"]) == f["transfers"] and len(f["shown"]) == f["partners"]
        assert all(r["feature"] in demo.EXPLAINED for r in c["reasons"])
        assert "node_id" not in str(c)
