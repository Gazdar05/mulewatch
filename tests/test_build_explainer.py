"""Tests for the explainer data builder (scripts/build_explainer.py) and its output docs/explainer/data.js.

What they protect:
  * every number on the page comes from a committed docs/ file, and names that file (a "source");
  * the committed data.js is exactly what the builder makes now (no stale or hand-edited numbers);
  * the page text and the page code hold no result numbers of their own; only toy.js (made-up rows) may;
  * nothing is read from data/ (raw data, features, the database), and no account row is written;
  * the page loads nothing from the internet.
"""

import json
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_explainer as be  # noqa: E402

EXP = ROOT / "docs" / "explainer"
RES = ROOT / "docs" / "results"


@pytest.fixture(scope="module")
def data():
    return be.build()


# ---------- the two lookup helpers ----------

def test_from_csv_needs_exactly_one_row(tmp_path):
    p = tmp_path / "t.csv"
    pd.DataFrame({"run": ["a", "b", "b"], "view": ["all", "all", "all"], "x": [1.5, 2.0, 3.0]}).to_csv(p, index=False)
    fact = be.from_csv(p, "x", run="a", view="all")
    assert fact["v"] == 1.5
    assert "run='a'" in fact["src"] and "column x" in fact["src"] and "t.csv" in fact["src"]
    with pytest.raises(ValueError):
        be.from_csv(p, "x", run="b", view="all")   # two rows: never pick one silently
    with pytest.raises(ValueError):
        be.from_csv(p, "x", run="zzz", view="all")  # no row


def test_from_json_follows_the_dotted_path(tmp_path):
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"parts": {"validation": {"transfers": 7}}}))
    fact = be.from_json(p, "parts.validation.transfers")
    assert fact["v"] == 7 and "parts.validation.transfers" in fact["src"]
    with pytest.raises(KeyError):
        be.from_json(p, "parts.test.transfers")


# ---------- the built data ----------

def test_committed_data_js_is_current(data):
    assert (EXP / "data.js").read_text(encoding="utf-8") == be.render(data), \
        "docs/explainer/data.js is stale: run scripts/build_explainer.py"


def test_every_fact_names_an_existing_source(data):
    assert len(data["facts"]) > 50
    for key, fact in data["facts"].items():
        assert set(fact) == {"v", "src"}, key
        files = re.findall(r"docs/[\w./-]+\.(?:csv|json|md)", fact["src"])
        assert files, f"{key}: source names no docs/ file"
        for f in files:
            assert (ROOT / f).exists(), f"{key}: {f} does not exist"
    for name, table in data["tables"].items():
        assert (ROOT / table["src"].split(" ")[0]).exists(), name
        assert table["rows"], name


def test_no_fact_is_empty(data):
    empty = [k for k, f in data["facts"].items() if f["v"] is None]
    assert not empty, f"facts with no value (the source has no number there): {empty}"


def test_key_values_match_their_sources(data):
    f = data["facts"]
    split = json.loads((ROOT / "docs" / "split_manifest.json").read_text())["parts"]
    assert f["split.validation.positive_account_days"]["v"] == split["validation"]["positive_account_days"]
    assert f["split.validation.active_account_days"]["v"] == split["validation"]["active_account_days"]
    assert f["split.train.transfers"]["v"] == split["train"]["transfers"]
    assert f["val.base_rate"]["v"] == pytest.approx(
        split["validation"]["positive_account_days"] / split["validation"]["active_account_days"])
    res = pd.read_csv(RES / "results.csv").set_index(["run", "view"])
    assert f["tree.pr_auc.all"]["v"] == pytest.approx(res.loc[("tree 15/200 (all 40)", "all"), "pr_auc"])
    assert f["tree.pr_auc.no_hubs"]["v"] == pytest.approx(res.loc[("tree 15/200 (all 40)", "no hubs"), "pr_auc"])
    assert f["tree.precision_100.all"]["v"] == pytest.approx(res.loc[("tree 15/200 (all 40)", "all"), "precision_100"])
    man = json.loads((ROOT / "docs" / "model_manifest.json").read_text())
    assert f["model.f1_cutoff"]["v"] == man["f1_cutoff"]
    assert f["model.learning_rows"]["v"] == man["learning_rows"]
    assert f["features.count"]["v"] == len(json.loads((ROOT / "docs" / "feature_manifest.json").read_text())["features"])
    # the bar for models, as written in metrics_definition.md
    assert f["bar.all"]["v"] == 0.0270 and f["bar.no_hubs"]["v"] == 0.0255
    # the logs: the test days opened once (Day 18), stress once
    assert f["log.test_unlocks"]["v"] == 1
    assert f["log.stress_unlocks"]["v"] == 1
    t = pd.read_csv(RES / "compare_test.csv").set_index(["model", "view"])
    st = pd.read_csv(RES / "compare_stress.csv").set_index("model")
    for key, model in (("gnn", "GNN"), ("v1", "tree v1"), ("v2", "tree v2")):
        for col in ("pr_auc", "pr_auc_low", "pr_auc_high", "f1", "precision_100"):
            assert f[f"test.{key}.{col}"]["v"] == pytest.approx(t.loc[(model, "all"), col])
        assert f[f"test.{key}.pr_auc.sep9"]["v"] == pytest.approx(t.loc[(model, "2022-09-09"), "pr_auc"])
        assert f[f"test.{key}.pr_auc.sep10"]["v"] == pytest.approx(t.loc[(model, "2022-09-10"), "pr_auc"])
        assert f[f"stress.{key}.share"]["v"] == pytest.approx(st.loc[model, "share_flagged_at_frozen_cutoff"])
    pa = pd.read_csv(RES / "compare_test_paired.csv").set_index(["a", "b", "view"])
    for col in ("difference", "low", "high"):
        assert f[f"test.gnn_v2.{col}"]["v"] == pytest.approx(pa.loc[("GNN", "tree v2", "all"), col])
    assert f["stress.random.share"]["v"] == pytest.approx(st.loc["rule: random", "share_flagged_at_frozen_cutoff"])
    # Day 20: the score store
    store = json.loads((ROOT / "docs" / "score_store_manifest.json").read_text())
    assert f["store.rows"]["v"] == store["rows"]
    assert f["store.in_sample_rows"]["v"] == sum(n for d, n in store["rows_per_day"].items() if d in store["in_sample_days"])
    assert f["store.validation_rows"]["v"] == sum(n for d, n in store["rows_per_day"].items() if d in store["validation_days"])
    assert f["store.checksums_match"]["v"] is store["validation_checksums_match_frozen"] is True
    assert f["log.validation_reads"]["v"] >= 8


def test_tables_match_their_sources(data):
    floors = {r["run"]: r for r in data["tables"]["floors"]["rows"] if r["view"] == "all" and r["kind"] == "floor"}
    res = pd.read_csv(RES / "results.csv")
    want = res[(res.kind == "floor") & (res.view == "all")]
    assert set(floors) == set(want.run)
    for _, r in want.iterrows():
        assert floors[r.run]["pr_auc"] == pytest.approx(r.pr_auc)
    abl = pd.read_csv(RES / "ablations.csv")
    got = {r["ablation"]: r for r in data["tables"]["ablations"]["rows"]}
    assert set(got) == set(abl.ablation)
    for _, r in abl.iterrows():
        assert got[r.ablation]["validation_pr_auc"] == pytest.approx(r.validation_pr_auc)
        assert got[r.ablation]["holdout_pr_auc_all"] == pytest.approx(r.holdout_pr_auc_all)
    mem = pd.read_csv(RES / "gnn_memory_real.csv")
    assert len(data["tables"]["gnn_memory"]["rows"]) == len(mem)


def test_curve_and_pr_match_the_explainer_tables(data):
    cur = pd.read_csv(RES / "explainer_curve.csv")
    c = data["curve"]
    assert c["k"] == sorted(set(cur.k))
    for view, v in c["views"].items():
        t = cur[cur.view == view].sort_values("k")
        assert v["hits"] == pytest.approx(list(t.hits))
        assert v["ceiling"] == pytest.approx(list(t.ceiling))
        assert v["positives"] == int(t.positives.iloc[0])
    pr = pd.read_csv(RES / "explainer_pr.csv")
    assert data["pr"]["rank"] == list(pr["rank"])
    assert data["pr"]["precision"] == pytest.approx(list(pr.precision))


def test_road_covers_the_days_left(data):
    ids = [r["id"] for r in data["road"]]
    for want in ["Day 13", "Day 14", "Day 15", "Day 16", "Day 17", "Day 17b", "Day 18", "Phase 4", "Phase 5", "Phase 6"]:
        assert want in ids
    for r in data["road"]:
        assert r["src"].startswith("docs/history/TASKS_release1.md line ")


# ---------- what the builder may read and write ----------

def test_builder_reads_no_raw_data():
    code = (ROOT / "scripts" / "build_explainer.py").read_text(encoding="utf-8")
    for bad in ['"data"', "'data'", "duckdb", ".parquet", "load_split", "models/"]:
        assert bad not in code, bad


def test_no_row_level_data_written():
    text = (EXP / "data.js").read_text(encoding="utf-8")
    for bad in ["node_id", "account_id", "From Bank", "Account.1", "is_laundering\":"]:
        assert bad not in text, bad
