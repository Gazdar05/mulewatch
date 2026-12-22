"""The local scoring service (Day 21, src/mulewatch/service.py).

Toy data only, except the last tests, which need the saved score store and run locally.
FastAPI is the `service` extra: CI skips this file until Day 22 adds the extra there.
"""

import json
import socket
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from mulewatch import graph, score_store as ss, service as sv  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DAYS = ("2022-09-03", "2022-09-07")
COLS = ["f_a", "f_b", "f_c"]


def toy_store(ties=False):
    rng = np.random.default_rng(0)
    rows = [(n, pd.Timestamp(d)) for d in DAYS for n in range(1, 9)]
    base = pd.DataFrame(rows, columns=["node_id", "day"])
    scores = base.assign(sample=[ss.sample_label(d) for d in base.day],
                         score_gnn=rng.normal(size=len(base)), score_tree_v1=rng.uniform(size=len(base)),
                         score_tree_v2=rng.normal(size=len(base)))
    if ties:  # nodes 1-3 share the top GNN score on Sep 3
        scores.loc[(scores.day == pd.Timestamp(DAYS[0])) & scores.node_id.isin([1, 2, 3]), "score_gnn"] = 9.0
    feats = base.assign(**{c: rng.normal(size=len(base)) for c in COLS})
    import lightgbm as lgb
    y = (feats.f_a + 0.5 * feats.f_b > 0).astype(int)
    booster = lgb.train({"objective": "binary", "verbose": -1, "min_data_in_leaf": 2, "num_leaves": 4, "seed": 0},
                        lgb.Dataset(feats[COLS], y), num_boost_round=5)
    scores = scores.assign(score_tree_v2=booster.predict(feats[COLS], raw_score=True))
    t3 = graph.day_index(DAYS[0]) * graph.DAY_MINUTES
    edges = pd.DataFrame({  # node 1 on Sep 3: sends 2 (to 2, 3), receives 1 (from 4) inside D-2..D, one too old
        "row_id": [1, 2, 3, 4, 5], "src": [1, 1, 4, 1, 5], "dst": [2, 3, 1, 2, 6],
        "t": [t3 + 10, t3 - graph.DAY_MINUTES, t3 - 2 * graph.DAY_MINUTES + 5, t3 - 3 * graph.DAY_MINUTES, t3],
        "usd": [100.0, 50.25, 10.0, 999.0, 1.0], "payment_format": ["ACH", "Cheque", "ACH", "ACH", "Wire"],
        "self_transfer": [0, 0, 0, 0, 0]})
    feats = feats.set_index(["day", "node_id"], drop=False).sort_index()
    return sv.Store(scores=scores, features=feats, edges=edges, booster=booster, columns=COLS,
                    info={"store_checksum": "toy", "model_sha256": {}})


class AnyDayStore(sv.Store):
    """A store that would answer for ANY day: proves the API's own guard."""

    calls = []

    def alerts(self, day, k):
        self.calls.append(day)
        return {"day": str(day.date()), "alerts": []}

    def score(self, node_id, day):
        self.calls.append(day)
        return {"day": str(day.date())}

    def explain(self, node_id, day, top=5):
        self.calls.append(day)
        return {"day": str(day.date())}


@pytest.fixture
def client():
    return TestClient(sv.create_app(toy_store()))


# ---------- 1. the API's own day guard (second guard after the score store)

@pytest.mark.parametrize("day", ["2022-09-02", "2022-09-09", "2022-09-10", "2022-09-11", "2022-09-18", "2022-9-7", "x", "2022-09-07T00:00"])
@pytest.mark.parametrize("path", ["/alerts?k=5&day=", "/score?node_id=1&day=", "/explain?node_id=1&day="])
def test_the_api_refuses_every_day_outside_sep_3_to_8_even_with_a_store_that_would_answer(path, day):
    base = toy_store()
    store = AnyDayStore(**{f: getattr(base, f) for f in ("scores", "features", "edges", "booster", "columns", "info")})
    store.calls = []
    r = TestClient(sv.create_app(store), raise_server_exceptions=False).get(path + day)
    assert r.status_code == 422, r.text
    assert store.calls == [], "the API asked the store about a day it must refuse first"


def test_the_store_itself_also_refuses_a_closed_day():
    with pytest.raises(ss.OutsideStore):
        toy_store().alerts(pd.Timestamp("2022-09-09"), 5)


# ---------- 2-3. ranks and alert lists

def test_tied_scores_share_a_place_and_are_never_broken_by_node_id():
    s = toy_store(ties=True).ranked()
    day = s[s.day == pd.Timestamp(DAYS[0])].set_index("node_id")
    assert list(day.loc[[1, 2, 3], "rank_gnn"]) == [1, 1, 1]
    assert day["rank_gnn"].drop([1, 2, 3]).min() == 4


def test_rank_one_is_the_highest_score():
    s = toy_store().ranked()
    for _, d in s.groupby("day"):
        assert d.loc[d.rank_gnn == 1, "score_gnn"].iloc[0] == d.score_gnn.max()
        assert d.loc[d.rank_tree_v2 == 1, "score_tree_v2"].iloc[0] == d.score_tree_v2.max()


def test_alerts_return_k_sorted_rows_and_every_tie_at_the_boundary(client):
    r = client.get("/alerts?day=2022-09-07&k=3").json()
    assert r["returned"] == 3 and r["tied_at_boundary"] == 0
    assert [a["rank_gnn"] for a in r["alerts"]] == [1, 2, 3]
    tied = TestClient(sv.create_app(toy_store(ties=True))).get("/alerts?day=2022-09-03&k=2").json()
    assert tied["returned"] == 3 and tied["tied_at_boundary"] == 1


@pytest.mark.parametrize("k", [0, -1, 1001, "x"])
def test_k_outside_1_to_1000_is_refused(client, k):
    assert client.get(f"/alerts?day=2022-09-07&k={k}").status_code == 422


# ---------- 4-5. in-sample warning, no labels

def test_every_in_sample_answer_carries_the_label_and_warning(client):
    for path in ("/alerts?k=2&day=", "/score?node_id=1&day=", "/explain?node_id=1&day="):
        r = client.get(path + "2022-09-03").json()
        assert r["sample"] == "in-sample" and r["warning"] == ss.WARNING
        v = client.get(path + "2022-09-07").json()
        assert v["sample"] == "validation" and "warning" not in v
        assert v["benchmark"] == sv.BENCHMARK


def label_like_keys(obj):
    if isinstance(obj, dict):
        return [k for k in obj if ss.LABEL_LIKE.search(k)] + [x for v in obj.values() for x in label_like_keys(v)]
    if isinstance(obj, list):
        return [x for v in obj for x in label_like_keys(v)]
    return []


def test_no_answer_has_a_label_like_key(client):
    for path in ("/health", "/alerts?k=8&day=2022-09-07", "/score?node_id=1&day=2022-09-07", "/explain?node_id=1&day=2022-09-03"):
        assert label_like_keys(client.get(path).json()) == [], path


def test_an_unknown_account_day_is_a_404(client):
    assert client.get("/score?node_id=99&day=2022-09-07").status_code == 404


# ---------- 6. start-up checks

def test_start_up_refuses_a_changed_store_or_model():
    good = {"model_sha256": {"score_gnn": "a", "score_tree_v1": "b", "score_tree_v2": "c"}}
    frozen = {"score_gnn": "a", "score_tree_v1": "b", "score_tree_v2": "c"}
    assert sv.startup_problems(good, frozen, frozen) == []
    assert sv.startup_problems(good, frozen, frozen | {"score_gnn": "z"})
    assert sv.startup_problems(good, frozen | {"score_tree_v2": "z"}, frozen)


# ---------- 7. loopback only

@pytest.mark.parametrize("host", ["0.0.0.0", "::", "localhost.", "192.168.1.5", ""])
def test_any_host_but_loopback_is_refused(host):
    with pytest.raises(ValueError):
        sv.check_host(host)


def test_the_live_server_listens_on_loopback_only():
    server = sv.make_server(sv.create_app(toy_store()), port=0)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    try:
        assert server.started
        sock = server.servers[0].sockets[0]
        host, port = sock.getsockname()[:2]
        assert host == "127.0.0.1"
        import httpx
        assert httpx.get(f"http://127.0.0.1:{port}/health", timeout=5).status_code == 200
    finally:
        server.should_exit = True
        thread.join(timeout=5)


# ---------- 8. no route to closed days or labels

def test_the_service_code_has_no_route_to_closed_days_or_labels():
    src = (ROOT / "src" / "mulewatch" / "service.py").read_text(encoding="utf-8")
    for banned in ("load_split", "part_edges", "FROM transactions", "baselines", "truth(", "is_laundering", "labels", "patterns"):
        assert banned not in src, banned


# ---------- 9-10. explanation and evidence

def test_reasons_add_up_to_the_tree_v2_raw_score(client):
    r = client.get("/explain?node_id=2&day=2022-09-07&top=3").json()
    assert r["base_value"] + r["contributions_total"] == pytest.approx(r["score_tree_v2"], abs=1e-9)
    assert len(r["reasons"]) == 3
    assert [abs(x["contribution"]) for x in r["reasons"]] == sorted((abs(x["contribution"]) for x in r["reasons"]), reverse=True)
    assert {x["feature"] for x in r["reasons"]} <= set(COLS)


def test_evidence_counts_only_the_three_day_window():
    e = sv.evidence(toy_store().edges, 1, pd.Timestamp(DAYS[0]))
    assert e["window"] == ["2022-09-01", "2022-09-03"]
    assert e["sent"] == {"transfers": 2, "partners": 2, "usd_total": 150.25, "by_format": {"ACH": 1, "Cheque": 1}}
    assert e["received"] == {"transfers": 1, "partners": 1, "usd_total": 10.0, "by_format": {"ACH": 1}}
    assert e["self_transfers"] == 0


def test_evidence_holds_no_raw_rows(client):
    r = client.get("/explain?node_id=1&day=2022-09-03").json()
    text = json.dumps(r["evidence"])
    assert "row_id" not in text and '"t"' not in text and "dst" not in text


# ---------- the real service (local only: needs the saved files)

REAL = (ROOT / ss.STORE_FILE).exists() and (ROOT / "data" / "graph" / "edges_train.parquet").exists()


@pytest.mark.parametrize("host", ["evil.example", "evil.example:8000", "127.0.0.1.evil.example"])
def test_a_web_page_on_another_name_cannot_use_the_service(client, host):
    # DNS rebinding: a hostile page points its own name at 127.0.0.1 and the browser sends that name as Host
    assert client.get("/health", headers={"host": host}).status_code == 400
    assert client.get("/alerts?day=2022-09-07&k=2", headers={"host": host}).status_code == 400


@pytest.mark.parametrize("host", ["127.0.0.1:8000", "localhost:8000"])
def test_this_computers_own_names_still_work(client, host):
    assert client.get("/health", headers={"host": host}).status_code == 200


def test_metrics_count_answers_refusals_and_failures_without_naming_an_account():
    store = toy_store()
    c = TestClient(sv.create_app(store), raise_server_exceptions=False)
    node = c.get("/alerts?day=2022-09-07&k=1").json()["alerts"][0]["node_id"]
    c.get("/alerts?day=2022-09-12&k=1")  # refused
    c.get("/score?day=2022-09-07&node_id=987654321")  # unknown
    c.get("/wp-login.php")  # not a route: must not become a new line
    c.get("/another-guess")

    def broken(*a, **k):
        raise RuntimeError("the store broke at 987654321")
    store.explain = broken
    r = c.get(f"/explain?day=2022-09-07&node_id={node}")
    assert r.status_code == 500
    m = c.get("/metrics").json()
    assert m["requests"]["/alerts"] == {"200": 1, "422": 1}
    assert m["requests"]["/score"] == {"404": 1} and m["requests"]["/explain"] == {"500": 1}
    assert m["requests"]["other"] == {"404": 2}
    assert m["failures"] == 1 and m["last_failure"]["route"] == "/explain" and m["last_failure"]["error"] == "RuntimeError"
    assert "987654321" not in str(m)
    assert set(m["slowest_ms"]) == set(m["requests"]) and all(v >= 0 for v in m["slowest_ms"].values())


@pytest.fixture(scope="module")
def real():
    pytest.importorskip("lightgbm")
    if not REAL:
        pytest.skip("needs the saved score store and graph files")
    return TestClient(sv.create_app(sv.load_store(ROOT)))


def test_real_health_reports_the_frozen_files(real):
    h = real.get("/health").json()
    man = json.loads((ROOT / "docs" / "score_store_manifest.json").read_text())
    assert h["store_checksum"] == man["checksum"] and h["model_sha256"] == man["model_sha256"]


def test_real_alerts_match_the_store_ranks(real):
    s = ss.load(ROOT / ss.STORE_FILE, ROOT / "docs" / "score_store_manifest.json")
    day = s[s.day == pd.Timestamp("2022-09-07")]
    top = day.nlargest(100, "score_gnn")
    r = real.get("/alerts?day=2022-09-07&k=100").json()
    assert [a["node_id"] for a in r["alerts"]][:100] == list(top.node_id) or r["tied_at_boundary"] > 0
    assert r["alerts"][0]["score_gnn"] == pytest.approx(top.score_gnn.iloc[0])


def test_real_explanations_add_up(real):
    r = real.get("/alerts?day=2022-09-07&k=1").json()["alerts"][0]
    e = real.get(f"/explain?node_id={r['node_id']}&day=2022-09-07").json()
    assert e["base_value"] + e["contributions_total"] == pytest.approx(e["score_tree_v2"], abs=1e-6)
    assert e["score_tree_v2"] == pytest.approx(r["score_tree_v2"], abs=1e-9)


def test_the_start_script_has_no_host_option():
    src = (ROOT / "scripts" / "serve.py").read_text(encoding="utf-8")
    assert "--host" not in src and "host=" not in src
    import subprocess, sys
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "serve.py"), "--host", "0.0.0.0"], capture_output=True, text=True)
    assert r.returncode != 0 and "unrecognized arguments" in r.stderr
