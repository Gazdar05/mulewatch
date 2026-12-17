"""Day 12: build and check the GNN graph inputs (docs/graph_definition.md).

Writes data/graph/edges_train.parquet and edges_validation.parquet (gitignored) and
docs/graph_manifest.json (committed): edge checksums, the TRAIN-only scaling, the seed rows and
the real-data leakage checks. Reads transfers of train and validation and the saved features;
reads TRAIN labels only to pick the tree's learning rows. No validation label is read. Test and
stress are never touched (graph.part_edges refuses them).

Run:  .venv/Scripts/python -I scripts/build_graph.py
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mulewatch import baselines, db, features, graph, model, splits  # noqa: E402

FILES = dict(out_dir=ROOT / "data" / "splits", manifest_path=ROOT / "docs" / "split_manifest.json")
SAVED = dict(features_dir=ROOT / "data" / "features", manifest_path=ROOT / "docs" / "feature_manifest.json")
OUT_DIR = ROOT / "data" / "graph"
MANIFEST = ROOT / "docs" / "graph_manifest.json"
PARTS = ("train", "validation")
TRAIN_DAYS = ("2022-09-03", "2022-09-04", "2022-09-05", "2022-09-06")
VALIDATION_DAYS = ("2022-09-07", "2022-09-08")


def edges_checksum(edges: pd.DataFrame) -> str:
    """SHA-256 of every edge column, rows taken in row_id order (so file order does not matter)."""
    e = edges.sort_values("row_id")
    h = hashlib.sha256()
    for c in graph.EDGE_COLUMNS:
        h.update(c.encode())
        if c == "payment_format":
            h.update("\n".join(e[c].astype(str)).encode())
        else:
            h.update(np.ascontiguousarray(e[c].to_numpy()).tobytes())
    return h.hexdigest()


def keys_checksum(keys: pd.DataFrame) -> str:
    k = keys[["node_id", "day"]].sort_values(["day", "node_id"])
    h = hashlib.sha256()
    h.update(k["node_id"].to_numpy(dtype=np.int64).tobytes())
    h.update(pd.to_datetime(k["day"]).to_numpy().astype("datetime64[s]").astype(np.int64).tobytes())
    return h.hexdigest()


def window_check(edges: pd.DataFrame, day, window: int = graph.WINDOW) -> dict:
    """T1/T4 on real data: graph.window_edges against a second rule written with calendar dates."""
    got = graph.window_edges(edges, day, window)
    when = graph.ORIGIN + pd.to_timedelta(edges["t"], unit="min")
    d = pd.Timestamp(day)
    expected = edges[(when.dt.normalize() >= d - pd.Timedelta(days=window - 1)) & (when.dt.normalize() <= d)]
    ok = set(got["row_id"]) == set(expected["row_id"])
    return {"ok": bool(ok), "edges": len(got),
            "first_minute": int(got["t"].min()) if len(got) else None,
            "last_minute": int(got["t"].max()) if len(got) else None,
            "end_of_day_minute": (graph.day_index(day) + 1) * graph.DAY_MINUTES}


def future_check(edges: pd.DataFrame, day, window: int = graph.WINDOW) -> bool:
    """T2 on real data: the day-D window is identical after deleting every later transfer."""
    end = (graph.day_index(day) + 1) * graph.DAY_MINUTES
    full = graph.window_edges(edges, day, window)
    past = graph.window_edges(edges[edges["t"] < end], day, window)
    return full["row_id"].sort_values().tolist() == past["row_id"].sort_values().tolist()


def save_edges(con, edges: pd.DataFrame, part: str) -> Path:
    path = OUT_DIR / f"edges_{part}.parquet"
    con.register("edges_out", edges)
    try:
        db.export_parquet(con, "edges_out", path, ("edges_out",))
    finally:
        con.unregister("edges_out")
    return path


def read_edges(part: str) -> pd.DataFrame:
    con = db.open_parquet({"edges": OUT_DIR / f"edges_{part}.parquet"})
    return con.execute("SELECT * FROM edges ORDER BY t, row_id").df()


def main() -> int:
    con = db.connect(ROOT / "data" / "mulewatch.duckdb", read_only=True)
    feature_manifest = json.loads(Path(SAVED["manifest_path"]).read_text(encoding="utf-8"))
    rates = feature_manifest["usd_rates"]
    split_checksum = splits.verify(**FILES)["account_days"][:16]

    parts = {}
    for part in PARTS:
        edges = graph.part_edges(con, part, rates, **FILES)
        save_edges(con, edges, part)
        saved = read_edges(part)
        days = (graph.ORIGIN + pd.to_timedelta(saved["t"], unit="min")).dt.strftime("%Y-%m-%d").value_counts().sort_index()
        parts[part] = {"edges": len(saved), "checksum": edges_checksum(saved),
                       "same_as_built": edges_checksum(saved) == edges_checksum(edges),
                       "edges_per_day": {k: int(v) for k, v in days.items()},
                       "self_transfers": int(saved["self_transfer"].sum())}
        print(part, parts[part]["edges"], "edges", parts[part]["checksum"][:16])

    train_features = features.load_features("train", **SAVED, short_history=True)
    truth = baselines.truth(con, "train", **FILES)
    learning = model.learning_rows(train_features, truth)
    transforms = graph.fit_transforms(learning)

    seeds = pd.concat([graph.seed_rows(train_features, truth, d) for d in TRAIN_DAYS], ignore_index=True)
    seeds_match = keys_checksum(seeds) == keys_checksum(learning)

    train_edges = read_edges("train")
    all_edges = pd.concat([train_edges, read_edges("validation")], ignore_index=True)
    checks = {}
    for day in TRAIN_DAYS + VALIDATION_DAYS:
        source = train_edges if day in TRAIN_DAYS else all_edges
        w = window_check(source, day)
        checks[day] = w | {"future_deleted_identical": future_check(source, day),
                           "growing_graph_edges": len(graph.window_edges(source, day, window=graph.day_index(day) + 1))}
    manifest = {
        "built_by": "scripts/build_graph.py", "decided": "Day 12, approved by Zayyan 2026-12-18 (1a, 2c, 3a+3c, 4a+4b, 5a, 6)",
        "split_checksum": split_checksum,
        "feature_checksums": {p: feature_manifest["parts"][p]["checksum"] for p in PARTS},
        "usd_rates": "docs/feature_manifest.json usd_rates (TRAIN, Day 6)",
        "window_days": graph.WINDOW, "node_count": int(con.execute("SELECT count(*) FROM accounts").fetchone()[0]),
        "edge_columns": list(graph.EDGE_COLUMNS), "edge_features": list(graph.EDGE_FEATURES),
        "node_inputs": list(graph.NODE_INPUTS),
        "never_inputs": ["node_id", "account", "bank", "is_hub", "typology", "label", "is_laundering",
                         "hour of day", "currency", "edge_time (filtering and sampling only)"],
        "parts": parts,
        "scaling": transforms | {"fitted_on": "TRAIN learning rows: Sep 3-6, hubs left out"},
        "seeds": {"rows": len(seeds), "positives": int(seeds["label"].sum()),
                  "per_day": {d: int((seeds["day"] == pd.Timestamp(d)).sum()) for d in TRAIN_DAYS},
                  "checksum": keys_checksum(seeds), "equal_to_tree_learning_rows": bool(seeds_match)},
        "real_checks": checks,
    }
    all_ok = (seeds_match and all(p["same_as_built"] for p in parts.values())
              and all(c["ok"] and c["future_deleted_identical"] for c in checks.values()))
    manifest["all_checks_pass"] = bool(all_ok)
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"seeds": manifest["seeds"], "checks": checks}, indent=1))
    print("ALL CHECKS PASS" if all_ok else "A CHECK FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
