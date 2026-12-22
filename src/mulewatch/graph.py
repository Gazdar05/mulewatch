"""Day 12: one graph per scored day, for the GNN. Plain-language rules: docs/graph_definition.md.

Approved by Zayyan on 2026-12-18 as 1a, 2c, 3a + 3c, 4a + 4b, 5a, 6:
- a node is an account (515,088, the node_id of docs/label_definition.md);
- the graph for day D holds the transfers from 00:00 on D-(window-1) up to, NOT including,
  00:00 on D+1 (main model: window 3, the tree's look-back);
- one edge per transfer; edge inputs: log dollars, payment format, self-transfer, age in days;
- node inputs: the 40 tree columns of day D (log-scaled and standardised with TRAIN statistics),
  an "empty" flag for each column that can be empty, and "active today";
- seeds (rows that carry a label) are the tree's learning rows: Sep 3-6, hubs left out.

Never inputs: node, account and bank ids, is_hub, typology, labels, the laundering flag, the
hour of day, the currency. The exact minute of each edge is kept as edge_time, for filtering and
time-aware sampling only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mulewatch import db, features, model, splits

ORIGIN = pd.Timestamp("2022-09-01")  # edge_time counts minutes from here
DAY_MINUTES = 1440
WINDOW = 3  # main model: D-2 .. D, the tree's look-back (option 2a)

EDGE_COLUMNS = ("row_id", "src", "dst", "t", "usd", "payment_format", "self_transfer")
FORMATS = ("ACH", "Bitcoin", "Cash", "Cheque", "Credit Card", "Reinvestment", "Wire")
EDGE_FEATURES = ("log_usd",) + tuple(f"format_{f}" for f in FORMATS) + ("self_transfer", "age_days")

# Columns that can be empty on TRAIN Sep 3-6 (measured Day 12). Any other empty value stops the build.
EMPTY_COLUMNS = ("max_usd_out", "max_usd_in", "max_usd_ach", "max_match", "total_match", "new_partner_share",
                 "best_match_today", "best_match_3d", "match_gap_minutes", "median_gap_minutes")
# Shares, ratios and the bank-size bin are already on a small scale: not logged.
NOT_LOGGED = ("ach_share", "new_partner_share", "max_match", "total_match", "best_match_today",
              "best_match_3d", "bank_size_bin")
NODE_INPUTS = features.FEATURES + tuple(f"{c}_empty" for c in EMPTY_COLUMNS) + ("active_today",)


# ---------------------------------------------------------------- edges

def edge_frame(con, part_rows: pd.DataFrame, rates: dict[str, float]) -> pd.DataFrame:
    """One row per transfer of `part_rows` (a frame with row_id): EDGE_COLUMNS only."""
    con.register("part_rows", part_rows[["row_id"]])
    con.register("fx_rates", pd.DataFrame({"currency": list(rates), "usd": list(rates.values())}))
    try:
        edges = db.run(con, "graph_edges")
    finally:
        con.unregister("part_rows")
        con.unregister("fx_rates")
    if tuple(edges.columns) != EDGE_COLUMNS:
        raise ValueError(f"edge columns {tuple(edges.columns)} are not the approved {EDGE_COLUMNS}")
    return edges


def part_edges(con, part: str, rates: dict[str, float], unlock_reason: str | None = None, **load) -> pd.DataFrame:
    """Edges of one split part. Test and stress refuse before anything is read."""
    if part in splits.LOCKED_PARTS and not (unlock_reason and unlock_reason.strip()):
        raise splits.TestLocked(f"{part!r} edges are built only on Day 18, with a logged unlock reason")
    rows = splits.load_split(part, unlock_reason=unlock_reason, **load)["transactions"]
    return edge_frame(con, rows, rates)


def day_index(day) -> int:
    """Sep 1 = 0, Sep 2 = 1, ..."""
    return int((pd.Timestamp(day).normalize() - ORIGIN) / pd.Timedelta(days=1))


def window_edges(edges: pd.DataFrame, day, window: int = WINDOW) -> pd.DataFrame:
    """Transfers from 00:00 on D-(window-1) up to, not including, 00:00 on D+1."""
    k = day_index(day)
    start, end = (k - window + 1) * DAY_MINUTES, (k + 1) * DAY_MINUTES
    return edges[(edges["t"] >= start) & (edges["t"] < end)]


def edge_matrix(win: pd.DataFrame, day) -> np.ndarray:
    """EDGE_FEATURES for each transfer in the window."""
    unknown = set(win["payment_format"]) - set(FORMATS)
    if unknown:
        raise ValueError(f"unknown payment formats {sorted(unknown)}")
    out = np.zeros((len(win), len(EDGE_FEATURES)), dtype=np.float32)
    out[:, 0] = np.log1p(win["usd"].to_numpy(dtype=float))
    fmt = win["payment_format"].to_numpy()
    for i, name in enumerate(FORMATS, start=1):
        out[:, i] = fmt == name
    out[:, -2] = win["self_transfer"].to_numpy()
    out[:, -1] = day_index(day) - win["t"].to_numpy() // DAY_MINUTES
    return out


# ---------------------------------------------------------------- nodes

def _signed_log(values: np.ndarray) -> np.ndarray:
    return np.sign(values) * np.log1p(np.abs(values))


def _scaled_raw(rows: pd.DataFrame) -> pd.DataFrame:
    """The 40 columns only (any other column is ignored), logged where they should be."""
    missing = [c for c in features.FEATURES if c not in rows.columns]
    if missing:
        raise ValueError(f"rows lack feature columns {missing}")
    raw = rows[list(features.FEATURES)].astype(float)
    for c in features.FEATURES:
        if c not in NOT_LOGGED:
            raw[c] = _signed_log(raw[c].to_numpy())
    return raw


def fit_transforms(rows: pd.DataFrame, last_day=None) -> dict:
    """Mean and standard deviation of each (logged) column, from TRAIN learning rows only."""
    days, last_day = pd.to_datetime(rows["day"]), last_day or model.LEARN_END  # release 2 passes the day before its check
    if days.min() < pd.Timestamp(model.LEARN_START) or days.max() > pd.Timestamp(last_day):
        raise ValueError(f"the GNN scaling is fitted on TRAIN learning rows only ({model.LEARN_START} to {last_day})")
    raw = _scaled_raw(rows)
    mean = raw.mean(skipna=True)
    std = raw.std(skipna=True, ddof=0).replace(0.0, 1.0).fillna(1.0)
    return {"mean": {c: float(mean[c]) for c in raw}, "std": {c: float(std[c]) for c in raw},
            "rows": len(rows), "not_logged": list(NOT_LOGGED), "empty_columns": list(EMPTY_COLUMNS)}


def node_matrix(day_rows: pd.DataFrame, transforms: dict, n_nodes: int, may_be_empty=()) -> np.ndarray:
    """NODE_INPUTS for every account; accounts without a row on day D are all zeros.
    may_be_empty: more columns whose empty values become the average (0), without a flag of their own (HI-Medium)."""
    raw = _scaled_raw(day_rows)
    bad = [c for c in raw if c not in (*EMPTY_COLUMNS, *may_be_empty) and raw[c].isna().any()]
    if bad:
        raise ValueError(f"unexpected empty values in {bad}")
    scaled = (raw - pd.Series(transforms["mean"])) / pd.Series(transforms["std"])
    block = np.concatenate([
        scaled.fillna(0.0).to_numpy(dtype=np.float32),
        raw[list(EMPTY_COLUMNS)].isna().to_numpy(dtype=np.float32),
        np.ones((len(raw), 1), dtype=np.float32),
    ], axis=1)
    x = np.zeros((n_nodes, len(NODE_INPUTS)), dtype=np.float32)
    x[day_rows["node_id"].to_numpy()] = block
    return x


# ---------------------------------------------------------------- seeds and the day graph

def seed_rows(train_features: pd.DataFrame, train_truth: pd.DataFrame, day) -> pd.DataFrame:
    """The tree's learning rows of day D (Sep 3-6, hubs left out), with their label."""
    rows = model.learning_rows(train_features, train_truth)
    rows = rows[rows["day"] == pd.Timestamp(day)]
    return rows[["node_id", "day", "label"]].sort_values("node_id").reset_index(drop=True)


def day_arrays(edges: pd.DataFrame, rows: pd.DataFrame, transforms: dict, day, seeds: pd.DataFrame,
               n_nodes: int, window: int = WINDOW, may_be_empty=()) -> dict:
    """Everything the GNN sees for day D, as numpy arrays.

    edges: EDGE_COLUMNS (any days); rows: feature rows (any days, only day D is used);
    seeds: node_id, day, label (labels go to y only, never into x or edge_attr).
    """
    day = pd.Timestamp(day)
    if len(seeds) and (pd.to_datetime(seeds["day"]) != day).any():
        raise ValueError("every seed must be on the scored day")
    win = window_edges(edges, day, window).sort_values(["t", "row_id"])
    day_rows = rows[pd.to_datetime(rows["day"]) == day]
    seeds = seeds.sort_values("node_id")
    return {
        "x": node_matrix(day_rows, transforms, n_nodes, may_be_empty),
        "edge_index": np.stack([win["src"].to_numpy(dtype=np.int64), win["dst"].to_numpy(dtype=np.int64)]),
        "edge_attr": edge_matrix(win, day),
        "edge_time": win["t"].to_numpy(dtype=np.int64),
        "seed_index": seeds["node_id"].to_numpy(dtype=np.int64),
        "y": seeds["label"].to_numpy(dtype=np.float32) if "label" in seeds else None,
    }


def to_data(arrays: dict):
    """A PyTorch Geometric Data object (needs the `gnn` extra)."""
    import torch
    from torch_geometric.data import Data

    t = {k: torch.from_numpy(np.array(v)) for k, v in arrays.items() if v is not None}  # copies
    data = Data(x=t["x"], edge_index=t["edge_index"], edge_attr=t["edge_attr"], edge_time=t["edge_time"])
    data.seed_index = t["seed_index"]
    if "y" in t:
        data.y = t["y"]
    return data
