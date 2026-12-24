"""A toy folder in the layout the service reads (Day 22), for CI and the container smoke test.

Random numbers only: no row, id, amount or score from the data. Same file names, columns, types and
checksum formulas as the real files, so the service's start-up checks run unchanged. Every manifest
says `"toy": true`, and the service reports it on /health.

Layout written under `root`:
    docs/{gnn,model,tree_v2,score_store,feature,graph}_manifest.json
    models/toy_gnn.bin, models/toy_tree_v1.bin, models/toy_tree_v2.txt
    data/scores/scores_sep03_sep08.parquet, data/features/{train,validation}.parquet,
    data/graph/edges_{train,validation}.parquet
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import db, features, graph, model, partners, release2_store as r2, score_store as ss, service

NODES = 40
PART_DAYS = {"train": ss.IN_SAMPLE_DAYS, "validation": ss.VALIDATION_DAYS}
EDGE_DAYS = {"train": ("2022-09-01", "2022-09-06"), "validation": ("2022-09-07", "2022-09-08")}
EDGES_PER_DAY = 60
TOY_NOTE = "TOY DATA: random numbers in the real layout, for tests only. Not a result of any kind."


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(frame: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Write through DuckDB like the real files, then read back the way the service reads."""
    con = db.open_parquet({})
    con.register("toy_out", frame)
    try:
        db.export_parquet(con, "toy_out", path, ("toy_out",))
    finally:
        con.unregister("toy_out")
    return db.open_parquet({"t": path}).execute("SELECT * FROM t").df()


def _features(rng, days) -> pd.DataFrame:
    keys = pd.DataFrame([(n, pd.Timestamp(d)) for d in days for n in range(1, NODES + 1)], columns=list(features.KEY))
    values = rng.normal(size=(len(keys), len(features.FEATURES)))
    values[rng.uniform(size=values.shape) < 0.05] = np.nan  # empty stays empty, as in the real files
    out = pd.concat([keys, pd.DataFrame(values, columns=list(features.FEATURES))], axis=1)
    out["day"] = out["day"].astype("datetime64[us]")
    return out


def _edges(rng, part: str, first_row: int) -> pd.DataFrame:
    first, last = (graph.day_index(d) for d in EDGE_DAYS[part])
    n = (last - first + 1) * EDGES_PER_DAY
    src, dst = rng.integers(1, NODES + 1, n), rng.integers(1, NODES + 1, n)
    return pd.DataFrame({
        "row_id": np.arange(first_row, first_row + n, dtype="int64"), "src": src.astype("int64"), "dst": dst.astype("int64"),
        "t": rng.integers(first * graph.DAY_MINUTES, (last + 1) * graph.DAY_MINUTES, n).astype("int64"),
        "usd": np.round(rng.lognormal(5, 1, n), 2), "payment_format": rng.choice(graph.FORMATS, n),
        "self_transfer": (src == dst).astype("int8")})


def build(root: str | Path, seed: int = 0) -> Path:
    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"{root} is not empty; the toy folder is written only into an empty folder")
    rng = np.random.default_rng(seed)
    docs, models = root / "docs", root / "models"
    docs.mkdir(parents=True)
    models.mkdir()
    dump = lambda name, obj: (docs / name).write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")  # noqa: E731

    # features, one file per part, checksummed with the real formula
    feats, feature_parts = {}, {}
    for part, days in PART_DAYS.items():
        feats[part] = _write(_features(rng, days), root / features.DEFAULT_DIR / f"{part}.parquet")
        feature_parts[part] = {"rows": len(feats[part]), "checksum": features._checksum(feats[part])}
    dump("feature_manifest.json", {"toy": True, "note": TOY_NOTE, "features": list(features.FEATURES), "parts": feature_parts})

    # tree v2: a small LightGBM fitted on a made-up target from the toy features
    columns = list(features.FEATURES)
    every = pd.concat(feats.values(), ignore_index=True)
    target = (every[columns[0]].fillna(0) + every[columns[1]].fillna(0) > 0).astype(int)
    booster = lgb.train({"objective": "binary", "verbose": -1, "num_leaves": 4, "min_data_in_leaf": 5, "seed": seed,
                         "deterministic": True}, lgb.Dataset(every[columns].to_numpy("float64"), target), num_boost_round=8)
    booster.save_model(str(models / "toy_tree_v2.txt"))
    booster = lgb.Booster(model_file=str(models / "toy_tree_v2.txt"))  # score with the saved file, as the service does
    (models / "toy_gnn.bin").write_bytes(b"toy GNN placeholder: the service never runs the GNN\n")
    (models / "toy_tree_v1.bin").write_bytes(b"toy tree v1 placeholder: the service never runs tree v1\n")
    files = {"score_gnn": "models/toy_gnn.bin", "score_tree_v1": "models/toy_tree_v1.bin", "score_tree_v2": "models/toy_tree_v2.txt"}
    shas = {name: _sha(root / rel) for name, rel in files.items()}
    for name, rel in ss.MANIFESTS.items():
        m = {"toy": True, "note": TOY_NOTE, "model_file": f"{files[name]} (toy)", "model_sha256": shas[name]}
        if name == "score_tree_v2":
            m["columns"] = columns
        dump(Path(rel).name, m)

    # scores: GNN as 16-bit values (like the frozen GNN), tree v2 from the toy tree, tree v1 random
    v2 = model.score(booster, every, columns, raw=True)
    scores = v2.rename(columns={"score": "score_tree_v2"}).assign(
        score_gnn=rng.normal(size=len(v2)).astype("float16").astype("float64"),
        score_tree_v1=rng.uniform(size=len(v2)))
    scores["sample"] = [ss.sample_label(d) for d in scores["day"]]
    scores = scores[ss.COLUMNS].sort_values(["day", "node_id"]).reset_index(drop=True)
    ss.save(scores, root / ss.STORE_FILE, docs / "score_store_manifest.json",
            extra={"toy": True, "note": TOY_NOTE, "model_sha256": shas})

    # edges, checksummed with the service's copy of the build_graph formula
    graph_parts, first_row = {}, 1
    for part in EDGE_DAYS:
        e = _write(_edges(rng, part, first_row), root / "data" / "graph" / f"edges_{part}.parquet")
        first_row += len(e)
        graph_parts[part] = {"edges": len(e), "checksum": service.edges_checksum(e[list(graph.EDGE_COLUMNS)])}
    dump("graph_manifest.json", {"toy": True, "note": TOY_NOTE, "parts": graph_parts})
    return root


def build_release2(root: str | Path, seed: int = 0) -> Path:
    """The release 2 layout (release2_store.py): one file per day, a small tree on all 86 columns, made-up GNN scores."""
    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"{root} is not empty; the toy folder is written only into an empty folder")
    rng, days, columns = np.random.default_rng(seed), service.SERVED_DAYS, [*features.FEATURES, *(c for g, cs in partners.GROUPS.items() if g != "activity" for c in cs)]
    keys = pd.DataFrame([(n, pd.Timestamp(d)) for d in days for n in range(1, NODES + 1)], columns=["node_id", "day"])
    rows = pd.concat([keys, pd.DataFrame(rng.normal(size=(len(keys), len(columns))), columns=columns)], axis=1)
    booster = lgb.train({"objective": "binary", "verbose": -1, "num_leaves": 4, "min_data_in_leaf": 5, "seed": seed, "deterministic": True},
                        lgb.Dataset(rows[columns].to_numpy("float64"), (rows[columns[0]] + rows[columns[1]] > 0).astype(int)), num_boost_round=30)
    (root / "models").mkdir(parents=True)
    (root / "docs").mkdir()
    booster.save_model(str(root / "models" / "toy_partner.txt"))
    booster = lgb.Booster(model_file=str(root / "models" / "toy_partner.txt"))
    (root / "models" / "toy_gnn_r2.bin").write_bytes(b"toy GNN placeholder: the service never runs the GNN\n")
    for d, own in rows.groupby("day"):
        d = d.strftime("%Y-%m-%d")
        _write(own, root / r2.rows_file(d))
        _write(pd.DataFrame({"node_id": own["node_id"], "score_partner": booster.predict(own[columns].to_numpy("float64"), raw_score=True),
                             "score_gnn": rng.normal(size=len(own))}), root / r2.scores_file(d))
    for i, d in enumerate(r2.EDGE_DAYS):
        t = graph.day_index(d) * graph.DAY_MINUTES + rng.integers(0, graph.DAY_MINUTES, EDGES_PER_DAY)
        src, dst = rng.integers(1, NODES + 1, EDGES_PER_DAY), rng.integers(1, NODES + 1, EDGES_PER_DAY)
        _write(pd.DataFrame({"row_id": np.arange(EDGES_PER_DAY) + 1 + i * EDGES_PER_DAY, "src": src, "dst": dst, "t": t, "usd": np.round(rng.lognormal(5, 1, EDGES_PER_DAY), 2),
                             "payment_format": rng.choice(graph.FORMATS, EDGES_PER_DAY), "self_transfer": (src == dst).astype("int8")})[list(graph.EDGE_COLUMNS)], root / r2.edges_file(d))
    models = {"partner": "models/toy_partner.txt", "gnn": "models/toy_gnn_r2.bin"}
    (root / r2.MANIFEST).write_text(json.dumps({"toy": True, "note": TOY_NOTE, "columns": columns, "models": {m: {"file": f, "sha256": _sha(root / f)} for m, f in models.items()},
                                                "files": {f: _sha(root / f) for f in r2.files()}}, indent=1) + "\n", encoding="utf-8")
    return root
