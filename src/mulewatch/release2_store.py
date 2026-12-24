"""Release 2 behind the local service: HI-Medium Sep 3-8, the partner tree first and the GNN as second opinion.

Same routes and same guards as release 1 (service.py). Two differences:
- a day has about 900,000 active accounts, so only scores and places are held in memory; an account's own columns and its
  transfers are read from the saved files when it is asked for
- the models learned from exactly these days, so every answer carries the in-sample warning
Seed 0 of each model is served. The published numbers are averages of seeds 0 to 2 on Sep 12-16 (docs/model_card_v3.md).
Files are written by scripts/build_service_r2.py and checked against docs/service_r2_manifest.json before anything is answered.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import db, graph, score_store as ss, service as sv

MANIFEST = "docs/service_r2_manifest.json"
EDGE_DAYS = ("2022-09-01", "2022-09-02", *sv.SERVED_DAYS)  # the window of Sep 3 starts on Sep 1
CHECKED_ROWS = 2_000  # per day, scored again at the start

rows_file = "data/hi_medium/rows_{}.parquet".format
scores_file = "data/service_r2/scores_{}.parquet".format


def edges_file(day: str) -> str:
    return f"data/{'hi_medium' if day in sv.SERVED_DAYS else 'service_r2'}/edges_{day}.parquet"


def files() -> list[str]:
    return [f(d) for f in (rows_file, scores_file) for d in sv.SERVED_DAYS] + [edges_file(d) for d in EDGE_DAYS]


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def with_places(s: pd.DataFrame) -> pd.DataFrame:
    """Place 1 is the highest score; equal scores share the best place (Day 5)."""
    return s.assign(**{f"rank_{m}": s[f"score_{m}"].rank(method="min", ascending=False).astype(int) for m in sv.RELEASE_2.models})


class DiskStore:
    release = sv.RELEASE_2

    def __init__(self, root: Path, scores: dict[str, pd.DataFrame], booster: lgb.Booster, columns: list, info: dict):
        self.root, self.booster, self.columns, self.info = root, booster, list(columns), info
        self._days = {d: with_places(s.sort_values("node_id", ignore_index=True)) for d, s in scores.items()}

    def _day(self, day: pd.Timestamp) -> pd.DataFrame:
        ss.sample_label(day)  # refuses every day but Sep 3-8
        return self._days[day.strftime("%Y-%m-%d")]

    def _row(self, node_id: int, day: pd.Timestamp):
        s = self._day(day)
        i = int(np.searchsorted(s["node_id"].to_numpy(), node_id))
        if i == len(s) or s["node_id"].iat[i] != node_id:
            raise KeyError(f"no account-day node {node_id} on {day.date()}")
        return s.iloc[i]

    def _item(self, r) -> dict:
        return {"node_id": int(r["node_id"])} | {k: v for m in self.release.models for k, v in ((f"score_{m}", float(r[f"score_{m}"])), (f"rank_{m}", int(r[f"rank_{m}"])))}

    def active(self, day: pd.Timestamp) -> int:
        return len(self._day(day))

    def alerts(self, day: pd.Timestamp, k: int) -> dict:
        place = f"rank_{self.release.ranks}"
        d = self._day(day)
        d = d[d[place] <= k].sort_values([place, "node_id"])
        return {"day": day.strftime("%Y-%m-%d"), "k": k, "returned": len(d), "tied_at_boundary": max(0, len(d) - k),
                "alerts": [self._item(r) for _, r in d.iterrows()]}

    def score(self, node_id: int, day: pd.Timestamp) -> dict:
        return {"day": day.strftime("%Y-%m-%d")} | self._item(self._row(node_id, day))

    def _columns_of(self, node_id: int, day: str) -> np.ndarray:
        con = db.open_parquet({"r": self.root / rows_file(day)})
        got = con.execute(f"SELECT {', '.join(self.columns)} FROM r WHERE node_id = ?", [int(node_id)]).df()
        if len(got) != 1:
            raise ss.StoreMismatch(f"{len(got)} rows for one account-day")
        return got.to_numpy("float64")[0]

    def _transfers_of(self, node_id: int, day: pd.Timestamp) -> pd.DataFrame:
        window = [d.strftime("%Y-%m-%d") for d in pd.date_range(end=day, periods=graph.WINDOW)]
        con = db.open_parquet({f"e{i}": self.root / edges_file(d) for i, d in enumerate(window)})
        cols = ", ".join(graph.EDGE_COLUMNS)
        return con.execute(" UNION ALL ".join(f"SELECT {cols} FROM e{i} WHERE src = $n OR dst = $n" for i in range(len(window))), {"n": int(node_id)}).df()

    def explain(self, node_id: int, day: pd.Timestamp, top: int = 5) -> dict:
        r, tree = self._row(node_id, day), self.release.reasons
        saved = float(r[f"score_{tree}"])
        x = self._columns_of(node_id, day.strftime("%Y-%m-%d"))
        return {"day": day.strftime("%Y-%m-%d"), "node_id": int(node_id), f"score_{tree}": saved, f"rank_{tree}": int(r[f"rank_{tree}"]),
                **sv.tree_reasons(self.booster, self.columns, x, saved, top, self.release.titles[tree]),
                "evidence": sv.evidence(self._transfers_of(node_id, day), int(node_id), day)}


def load_store(root: str | Path) -> DiskStore:
    """Every file checked against the manifest first; any difference stops the service."""
    root = Path(root)
    m = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    if sorted(m["files"]) != sorted(files()):
        raise ss.StoreMismatch("the manifest lists other files than the service reads")
    want = m["files"] | {v["file"]: v["sha256"] for v in m["models"].values()}
    changed = [f for f, h in want.items() if not (root / f).exists() or sha256(root / f) != h]
    if changed:
        raise ss.StoreMismatch(f"missing or changed since the manifest was written: {', '.join(changed)}")
    booster = lgb.Booster(model_file=str(root / m["models"][sv.RELEASE_2.reasons]["file"]))
    scores = {d: db.open_parquet({"s": root / scores_file(d)}).execute("SELECT node_id, score_partner, score_gnn FROM s").df() for d in sv.SERVED_DAYS}
    store = DiskStore(root, scores, booster, m["columns"], {"store_checksum": hashlib.sha256(json.dumps(m["files"], sort_keys=True).encode()).hexdigest(),
                                                           "model_sha256": {f"score_{k}": v["sha256"] for k, v in m["models"].items()}, "toy": m["toy"]})
    for d in sv.SERVED_DAYS:
        con = db.open_parquet({"r": root / rows_file(d), "s": root / scores_file(d)})
        t = con.execute(f"SELECT s.score_partner AS saved, {', '.join('r.' + c for c in store.columns)} FROM r JOIN s ON r.node_id = s.node_id "
                        f"ORDER BY r.node_id LIMIT {CHECKED_ROWS}").df()
        again = booster.predict(t[store.columns].to_numpy("float64"), raw_score=True)
        if con.execute("SELECT (SELECT count(*) FROM r) - (SELECT count(*) FROM s)").fetchone()[0] or not np.allclose(again, t["saved"], rtol=0, atol=1e-9):
            raise ss.StoreMismatch(f"{d}: the tree does not give the saved scores on the saved columns")
    return store
