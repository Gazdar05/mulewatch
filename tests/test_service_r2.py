"""The local service on the release 2 models (src/mulewatch/release2_store.py): made-up data in the real layout, plus the real files when present."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from mulewatch import db, release2_store as r2, score_store as ss, service as sv, toy_root  # noqa: E402
from mulewatch.investigator import tools as tl, v2  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return toy_root.build_release2(tmp_path_factory.mktemp("r2") / "root")


@pytest.fixture(scope="module")
def store(root):
    return r2.load_store(root)


@pytest.fixture(scope="module")
def client(store):
    return TestClient(v2.add_ask(sv.create_app(store), store))


def test_the_partner_tree_sets_the_place_and_the_gnn_is_the_second_opinion(client, root):
    h = client.get("/health").json()
    assert (h["release"], h["ranks"], h["second"], h["reasons"], h["toy"]) == ("release 2", "partner", "gnn", "partner", True)
    a = client.get("/alerts?day=2022-09-07&k=5").json()
    s = db.open_parquet({"t": root / r2.scores_file("2022-09-07")}).execute("SELECT * FROM t").df()
    place = {n: int((s["score_partner"] > x).sum()) + 1 for n, x in zip(s["node_id"], s["score_partner"])}
    assert {x["node_id"]: x["rank_partner"] for x in a["alerts"]} == {n: p for n, p in place.items() if p <= 5}
    assert [x["rank_partner"] for x in a["alerts"]] == sorted(p for p in place.values() if p <= 5)
    one = a["alerts"][0]
    assert one["rank_gnn"] == int((s["score_gnn"] > one["score_gnn"]).sum()) + 1
    assert client.get(f"/score?node_id={one['node_id']}&day=2022-09-07").json().items() >= one.items()


def test_every_served_day_is_marked_in_sample_because_release_2_learned_from_it(client):
    for day in sv.SERVED_DAYS:
        a = client.get(f"/alerts?day={day}&k=1").json()
        assert a["sample"] == "in-sample" and a["warning"] == sv.RELEASE_2.warning and "HI-Medium" in a["benchmark"]
    assert "Sep 12-16" in sv.RELEASE_2.warning


@pytest.mark.parametrize("day", ["2022-09-02", "2022-09-09", "2022-09-12", "2022-09-16", "2022-09-18"])
def test_no_other_day_is_served(client, store, day):
    assert client.get(f"/alerts?day={day}&k=5").status_code == 422
    with pytest.raises(ss.OutsideStore):
        store.alerts(pd.Timestamp(day), 5)
    with pytest.raises(ss.OutsideStore):
        store.explain(1, pd.Timestamp(day), 5)


def test_the_reasons_add_up_and_the_transfers_are_counted_from_three_days(client, root):
    node = client.get("/alerts?day=2022-09-03&k=1").json()["alerts"][0]["node_id"]
    e = client.get(f"/explain?node_id={node}&day=2022-09-03&top=40").json()
    assert abs(e["base_value"] + e["contributions_total"] - e["score_partner"]) < 1e-6 and len(e["reasons"]) == 40
    files = [root / r2.edges_file(d) for d in ("2022-09-01", "2022-09-02", "2022-09-03")]
    t = pd.concat([db.open_parquet({"t": f}).execute("SELECT * FROM t").df() for f in files])
    sent = t[(t["src"] == node) & (t["dst"] != node)]
    assert e["evidence"]["window"] == ["2022-09-01", "2022-09-03"]
    assert (e["evidence"]["sent"]["transfers"], e["evidence"]["sent"]["partners"]) == (len(sent), sent["dst"].nunique())
    assert abs(e["evidence"]["sent"]["usd_total"] - sent["usd"].sum()) < 0.01


def test_an_unknown_account_is_a_404(client):
    assert client.get("/score?node_id=999999&day=2022-09-07").status_code == client.get("/explain?node_id=999999&day=2022-09-07").status_code == 404


def test_equal_scores_share_the_best_place():
    f = r2.with_places(pd.DataFrame({"node_id": [1, 2, 3, 4], "score_partner": [1.0, 5.0, 5.0, 0.0], "score_gnn": [1.0, 2.0, 3.0, 4.0]}))
    assert f["rank_partner"].tolist() == [3, 1, 1, 4] and f["rank_gnn"].tolist() == [4, 3, 2, 1]


@pytest.mark.parametrize("which", ["model", "scores", "rows", "edges"])
def test_a_changed_file_stops_the_service(tmp_path, which):
    root = toy_root.build_release2(tmp_path / "root")
    if which == "model":
        with open(root / json.loads((root / r2.MANIFEST).read_text())["models"]["gnn"]["file"], "ab") as f:
            f.write(b"!")
    else:
        rel = {"scores": r2.scores_file, "rows": r2.rows_file, "edges": r2.edges_file}[which]("2022-09-05")
        frame = db.open_parquet({"t": root / rel}).execute("SELECT * FROM t").df()
        frame.loc[0, {"scores": "score_gnn", "rows": "out_count", "edges": "usd"}[which]] = 12345.0
        toy_root._write(frame, root / rel)
    with pytest.raises(ss.StoreMismatch):
        r2.load_store(root)


def test_no_answer_and_no_file_has_a_label_and_the_code_never_names_one(client, root):
    for path in ("/health", "/alerts?day=2022-09-07&k=3", "/score?node_id=1&day=2022-09-07", "/explain?node_id=1&day=2022-09-07"):
        body = client.get(path).json()
        assert not tl._labels(body), path
    src = (ROOT / "src" / "mulewatch" / "release2_store.py").read_text(encoding="utf-8")
    for banned in ("truth", "is_laundering", "transaction_labels", ".duckdb", "patterns"):
        assert banned not in src, banned
    assert not [p for p in root.rglob("*") if "truth" in p.name]


def test_the_investigator_answers_with_the_names_of_release_2(client):
    a = client.get("/ask", params={"q": "top 3 on Sep 7"}).json()
    assert a["status"] == "answer" and "Top 3 by partner tree place on Sep 7" in a["text"] and "HI-Medium" in a["text"] and sv.RELEASE_2.warning in a["text"]
    first = a["outputs"][0]["alerts"][0]
    s = client.get("/ask", params={"q": "score of place 1 on Sep 7"}).json()["text"]
    assert f"Account {first['node_id']}, partner tree place 1 on Sep 7." in s and f"GNN: raw score {v2._n(first['score_gnn'])}, place {first['rank_gnn']}." in s
    r = client.get("/ask", params={"q": "why is place 1 on Sep 7 flagged"}).json()["text"]
    assert "What moves the partner tree's score most" in r and "The GNN, which sets the place" not in r
    for q in ("why was it flagged?", "top 3 on Sep 12", "who is behind place 1 on Sep 7"):
        t = client.get("/ask", params={"q": q}).json()
        assert t["status"] == "refused" and "GNN place" not in t["text"] and "HI-Small" not in t["text"], t["text"]


def test_release_1_answers_are_unchanged():
    assert sv.RELEASE_1.models == ("gnn", "tree_v2") and sv.RELEASE_1.warning == ss.WARNING and sv.RELEASE_1.benchmark == sv.BENCHMARK


real = pytest.mark.skipif(not (ROOT / r2.scores_file("2022-09-08")).exists(), reason="the release 2 files are only on the laptop")


@real
def test_the_real_files_are_the_frozen_models_and_their_scores():
    m = json.loads((ROOT / r2.MANIFEST).read_text(encoding="utf-8"))
    frozen = json.loads((ROOT / "docs" / "hi_medium_frozen.json").read_text(encoding="utf-8"))["recipes"]
    for name in ("partner", "gnn"):
        assert {k: m["models"][name][k] for k in ("file", "sha256")} == {k: frozen[name]["seeds"]["0"][k] for k in ("file", "sha256")}
    assert m["same_as_saved_on_Sep_9"] == {"partner": True, "gnn": True} and m["toy"] is False
