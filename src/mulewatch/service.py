"""The local scoring service (Day 21): the saved scores of Sep 3-8 behind a small web API.

What it does:
- /health   which frozen files it serves (model sha256s, store checksum) and the in-sample warning
- /alerts   one day's alert list: every account-day the GNN ranks K or better (Day 5 tie rule)
- /score    one account-day: GNN and tree v2 score and rank
- /explain  why tree v2 scored it so (TreeSHAP reasons that add up to its raw score) plus counts of
            the account's transfers in the 3-day window (totals only, never single transfers)
- /metrics  since the start: answers by route and status, slowest answer, failures (no account, no query)

What it cannot do, by construction:
- serve any day outside Sep 3-8: the API refuses the day before it asks the store, and the store
  refuses it again (score_store.sample_label); the test and stress days were never loaded
- give ground truth: nothing in this file reads the split, the truth tables or the raw data base
- listen beyond this computer: the only host it accepts is 127.0.0.1
- answer a web page that points its own name at 127.0.0.1 (DNS rebinding): only LOCAL_NAMES are answered

Sep 3-6 answers carry the IN-SAMPLE warning (the models were fitted on those days). Every answer
says the models were evaluated on a public synthetic benchmark. Accounts appear only as node_id.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import db, features, graph, model, score_store as ss

APP_HOST = "127.0.0.1"
LOCAL_NAMES = [APP_HOST, "localhost", "testserver"]  # testserver: FastAPI's in-process client (investigator, tests)
MAX_K = 1000
MAX_TOP = 40
SERVED_DAYS = (*ss.IN_SAMPLE_DAYS, *ss.VALIDATION_DAYS)
DAY_SHAPE = re.compile(r"\d{4}-\d{2}-\d{2}")
EDGE_PARTS = ("train", "validation")  # the only edge files there are: Sep 1-6 and Sep 7-8
BENCHMARK = ("Scores of models evaluated on a public synthetic benchmark (IBM AMLworld HI-Small). "
             "Not real bank data and not a real-bank accuracy.")
RANKED = ("gnn", "tree_v2")  # the GNN ranks; tree v2 is the second opinion with reasons


class NotServed(ValueError):
    """A day the service does not serve."""


def parse_day(text: str) -> pd.Timestamp:
    """The API's own day guard: strict YYYY-MM-DD and one of Sep 3-8, nothing else."""
    if not isinstance(text, str) or not DAY_SHAPE.fullmatch(text) or text not in SERVED_DAYS:
        raise NotServed(f"day must be one of {', '.join(SERVED_DAYS)} written as YYYY-MM-DD")
    return pd.Timestamp(text)


def check_host(host: str) -> str:
    if host != APP_HOST:
        raise ValueError(f"the service listens on {APP_HOST} only, not {host!r}")
    return host


def _clean(x):
    """JSON-safe number: empty (NaN) becomes null, numpy types become Python types."""
    if x is None:
        return None
    x = float(x) if isinstance(x, (np.floating, float)) else x
    if isinstance(x, float) and math.isnan(x):
        return None
    return int(x) if isinstance(x, np.integer) else x


def evidence(edges: pd.DataFrame, node_id: int, day: pd.Timestamp) -> dict:
    """Totals of the account's transfers in the 3-day window D-2..D: no single transfer, no time."""
    win = graph.window_edges(edges, day)
    first = (day - pd.Timedelta(days=graph.WINDOW - 1)).strftime("%Y-%m-%d")
    out = {"window": [first, day.strftime("%Y-%m-%d")]}
    for side, mine, other in (("sent", "src", "dst"), ("received", "dst", "src")):
        e = win[(win[mine] == node_id) & (win[other] != node_id)]
        out[side] = {"transfers": int(len(e)), "partners": int(e[other].nunique()),
                     "usd_total": round(float(e["usd"].sum()), 2),
                     "by_format": {str(k): int(v) for k, v in e["payment_format"].value_counts().sort_index().items()}}
    out["self_transfers"] = int(((win["src"] == node_id) & (win["dst"] == node_id)).sum())
    return out


@dataclass
class Store:
    scores: pd.DataFrame  # score_store.COLUMNS
    features: pd.DataFrame  # node_id, day and tree v2's columns, same account-days as scores
    edges: pd.DataFrame  # graph.EDGE_COLUMNS, Sep 1-8 only
    booster: lgb.Booster  # tree v2
    columns: list
    info: dict  # store checksum and model sha256s, for /health
    _ranked: pd.DataFrame | None = field(default=None, repr=False)

    def ranked(self) -> pd.DataFrame:
        """Ranks within each day, 1 = highest score; tied scores share the best place (Day 5)."""
        if self._ranked is None:
            s = self.scores.copy()
            for m in RANKED:
                s[f"rank_{m}"] = s.groupby("day")[f"score_{m}"].rank(method="min", ascending=False).astype(int)
            self._ranked = s.set_index(["day", "node_id"], drop=False).sort_index()
        return self._ranked.reset_index(drop=True)

    def _by_key(self) -> pd.DataFrame:
        self.ranked()
        return self._ranked

    def _row(self, node_id: int, day: pd.Timestamp) -> pd.Series:
        ss.sample_label(day)
        try:
            return self._by_key().loc[(day, node_id)]
        except KeyError:
            raise KeyError(f"no account-day node {node_id} on {day.date()}") from None

    @staticmethod
    def _item(r) -> dict:
        return {"node_id": int(r["node_id"])} | {k: _clean(r[k]) for m in RANKED for k in (f"score_{m}", f"rank_{m}")}

    def alerts(self, day: pd.Timestamp, k: int) -> dict:
        ss.sample_label(day)
        d = self._by_key().loc[day]
        d = d[d["rank_gnn"] <= k].sort_values("rank_gnn", kind="stable")
        return {"day": day.strftime("%Y-%m-%d"), "k": k, "returned": len(d), "tied_at_boundary": max(0, len(d) - k),
                "alerts": [self._item(r) for _, r in d.iterrows()]}

    def score(self, node_id: int, day: pd.Timestamp) -> dict:
        return {"day": day.strftime("%Y-%m-%d")} | self._item(self._row(node_id, day))

    def explain(self, node_id: int, day: pd.Timestamp, top: int = 5) -> dict:
        r = self._row(node_id, day)
        x = self.features.loc[[(day, node_id)], self.columns]
        best = self.booster.best_iteration or None
        contrib = self.booster.predict(x.to_numpy(dtype="float64"), num_iteration=best, pred_contrib=True)[0]
        base, parts = float(contrib[-1]), contrib[:-1]
        total = float(parts.sum())
        if abs(base + total - float(r["score_tree_v2"])) > 1e-6:
            raise ss.StoreMismatch("tree v2's reasons do not add up to its saved score")
        order = np.argsort(-np.abs(parts), kind="stable")[:top]
        reasons = [{"feature": self.columns[i], "value": _clean(x.iloc[0, i]), "contribution": float(parts[i])}
                   for i in order]
        return {"day": day.strftime("%Y-%m-%d"), "node_id": int(node_id), "score_tree_v2": float(r["score_tree_v2"]),
                "rank_tree_v2": int(r["rank_tree_v2"]), "base_value": base, "contributions_total": total,
                "reasons": reasons, "evidence": evidence(self.edges, int(node_id), day)}


def _stamp(day: pd.Timestamp, body: dict) -> dict:
    sample = ss.sample_label(day)
    out = {"sample": sample, "benchmark": BENCHMARK} | body
    if sample == "in-sample":
        out["warning"] = ss.WARNING
    return out


class Metrics:
    """Counts kept in memory since the start. Routes only: never a query, an account or an error text."""

    def __init__(self):
        self.since = pd.Timestamp.now().isoformat(timespec="seconds")
        self.requests: dict[str, dict[str, int]] = {}
        self.slowest_ms: dict[str, float] = {}
        self.failures, self.last_failure = 0, None

    def add(self, route: str, status: int, seconds: float, error: Exception | None = None) -> None:
        by = self.requests.setdefault(route, {})
        by[str(status)] = by.get(str(status), 0) + 1
        self.slowest_ms[route] = max(self.slowest_ms.get(route, 0.0), round(seconds * 1000, 1))
        if status >= 500:
            self.failures += 1
            self.last_failure = {"route": route, "error": type(error).__name__ if error else None,
                                 "at": pd.Timestamp.now().isoformat(timespec="seconds")}

    def body(self) -> dict:
        return {"since": self.since, "requests": self.requests, "slowest_ms": self.slowest_ms,
                "failures": self.failures, "last_failure": self.last_failure}


def create_app(store: Store):
    from fastapi import Depends, FastAPI, HTTPException, Query
    from starlette.middleware.trustedhost import TrustedHostMiddleware

    app = FastAPI(title="MuleWatch local scoring service", version="day21",
                  description=BENCHMARK + " Serves Sep 3-8 only.", docs_url="/docs", redoc_url=None)
    metrics = Metrics()

    @app.middleware("http")
    async def count(request, call_next):
        path, start = request.url.path, time.perf_counter()
        route = path if any(getattr(r, "path", None) == path for r in app.routes) else "other"
        try:
            response = await call_next(request)
        except Exception as e:  # counted, then left to FastAPI: a plain 500 for the caller, the trace on the console
            metrics.add(route, 500, time.perf_counter() - start, e)
            raise
        metrics.add(route, response.status_code, time.perf_counter() - start)
        return response

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=LOCAL_NAMES)  # outermost: runs before everything

    def day_param(day: str = Query(..., description="YYYY-MM-DD, Sep 3-8 2022 only")) -> pd.Timestamp:
        try:
            return parse_day(day)
        except NotServed as e:
            raise HTTPException(status_code=422, detail=str(e)) from None

    def answer(day, call):
        try:
            return _stamp(day, call())
        except ss.OutsideStore as e:
            raise HTTPException(status_code=422, detail=str(e)) from None
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e.args[0])) from None

    @app.get("/health")
    def health():
        return {"status": "ok", "toy": bool(store.info.get("toy", False)), "benchmark": BENCHMARK, "days": list(SERVED_DAYS),
                "in_sample_days": list(ss.IN_SAMPLE_DAYS), "warning": ss.WARNING,
                "store_checksum": store.info.get("store_checksum"), "model_sha256": store.info.get("model_sha256")}

    @app.get("/metrics")
    def metrics_route():
        return metrics.body()

    @app.get("/alerts")
    def alerts(day: pd.Timestamp = Depends(day_param), k: int = Query(100, ge=1, le=MAX_K)):
        return answer(day, lambda: store.alerts(day, k))

    @app.get("/score")
    def score(node_id: int, day: pd.Timestamp = Depends(day_param)):
        return answer(day, lambda: store.score(node_id, day))

    @app.get("/explain")
    def explain(node_id: int, day: pd.Timestamp = Depends(day_param), top: int = Query(5, ge=1, le=MAX_TOP)):
        return answer(day, lambda: store.explain(node_id, day, top))

    return app


# ---------------------------------------------------------------- start-up from the saved files

def startup_problems(store_manifest: dict, frozen: dict, actual: dict) -> list[str]:
    """frozen: model sha256 from each model manifest; actual: sha256 of each model file now."""
    found = []
    if store_manifest.get("model_sha256") != frozen:
        found.append("the score store was made with other model files than the frozen ones")
    found += [f"{name} model file differs from its frozen sha256" for name in frozen if actual.get(name) != frozen[name]]
    return found


def edges_checksum(edges: pd.DataFrame) -> str:
    """Same formula as scripts/build_graph.py (sha256 over EDGE_COLUMNS in row_id order)."""
    e = edges.sort_values("row_id")
    h = hashlib.sha256()
    for c in graph.EDGE_COLUMNS:
        h.update(c.encode())
        if c == "payment_format":
            h.update("\n".join(e[c].astype(str)).encode())
        else:
            h.update(np.ascontiguousarray(e[c].to_numpy()).tobytes())
    return h.hexdigest()


def load_store(root: str | Path) -> Store:
    """Every saved file checked before the service answers anything; any difference stops it."""
    root = Path(root)
    read = lambda rel: json.loads((root / rel).read_text(encoding="utf-8"))  # noqa: E731
    manifests = {name: read(rel) for name, rel in ss.MANIFESTS.items()}
    frozen = {name: m["model_sha256"] for name, m in manifests.items()}
    files = {name: root / m["model_file"].split(" ")[0] for name, m in manifests.items()}
    actual = {name: hashlib.sha256(p.read_bytes()).hexdigest() for name, p in files.items()}
    store_man = read("docs/score_store_manifest.json")
    problems = startup_problems(store_man, frozen, actual)
    if problems:
        raise ss.StoreMismatch("; ".join(problems))

    scores = ss.load(root / ss.STORE_FILE, root / "docs" / "score_store_manifest.json")
    columns = model.check_columns(manifests["score_tree_v2"]["columns"])
    feats = pd.concat([features.load_features(p, root / features.DEFAULT_DIR, root / features.DEFAULT_MANIFEST)
                       for p in EDGE_PARTS], ignore_index=True)[["node_id", "day", *columns]]
    feats["day"] = feats["day"].astype(scores["day"].dtype)
    feats = feats.set_index(["day", "node_id"], drop=False).sort_index()

    graph_man = read("docs/graph_manifest.json")["parts"]
    parts = []
    for p in EDGE_PARTS:
        e = db.open_parquet({"edges": root / "data" / "graph" / f"edges_{p}.parquet"}).execute(
            "SELECT * FROM edges").df()[list(graph.EDGE_COLUMNS)]
        if edges_checksum(e) != graph_man[p]["checksum"]:
            raise ss.StoreMismatch(f"edges_{p}.parquet differs from docs/graph_manifest.json")
        parts.append(e)
    edges = pd.concat(parts, ignore_index=True)
    if edges["t"].max() >= (graph.day_index(SERVED_DAYS[-1]) + 1) * graph.DAY_MINUTES:
        raise ss.StoreMismatch("an edge file holds a transfer after Sep 8")

    booster = lgb.Booster(model_file=str(files["score_tree_v2"]))
    keys = scores.set_index(["day", "node_id"]).index
    if not keys.equals(feats.index.sort_values()) and not keys.sort_values().equals(feats.index):
        raise ss.StoreMismatch("saved features and saved scores cover different account-days")
    redo = model.score(booster, feats.reset_index(drop=True), columns, raw=True)
    check = scores[["node_id", "day", "score_tree_v2"]].merge(redo, on=["node_id", "day"], validate="one_to_one")
    if len(check) != len(scores) or not np.allclose(check["score"], check["score_tree_v2"], rtol=0, atol=1e-9):
        raise ss.StoreMismatch("tree v2 on the saved features does not give the saved scores")
    return Store(scores=scores, features=feats, edges=edges, booster=booster, columns=columns,
                 info={"store_checksum": store_man["checksum"], "model_sha256": store_man["model_sha256"],
                       "toy": bool(store_man.get("toy", False))})


def make_server(app, port: int, host: str = APP_HOST):
    import uvicorn

    check_host(host)
    return uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning"))


def run(app, port: int = 8000, host: str = APP_HOST) -> None:
    make_server(app, port, host).run()
