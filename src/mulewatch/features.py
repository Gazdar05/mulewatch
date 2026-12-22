"""Day 6-8: the features. Plain-language definitions are in docs/feature_definition.md.

One row per active account-day D. A feature may use transfers of D and of the 2 days before it,
never a later one. The only thing learned from data is the US dollar value of each currency, and
it is learned from TRAIN rows only. Labels, typology and the hub tag are never read here.

Only train and validation are ever saved. Test and stress can be built in memory on Day 18, with
a logged unlock reason (see splits.load_split).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mulewatch import db, metrics, splits

GROUPS = {
    "activity today": ("out_count", "in_count", "self_count", "partners", "out_partners",
                       "in_partners", "partner_banks"),
    "payment type today": ("ach_out", "ach_in", "ach_share", "cheque_count", "credit_card_count",
                           "cash_count", "wire_count", "bitcoin_count"),
    "dollars today": ("usd_out", "usd_in", "max_usd_out", "max_usd_in", "max_usd_ach",
                      "max_match", "total_match"),
    "two days before": ("prev_out_count", "prev_in_count", "prev_partners", "prev_ach_count",
                        "prev_usd_out", "prev_usd_in"),
    "new partners": ("new_partners", "new_partner_share"),
    # Day 7
    "onward speed": ("best_match_today", "best_match_3d", "match_gap_minutes"),
    "bursts": ("max_in_60min", "median_gap_minutes"),
    "bank size": ("bank_size_bin",),
    # Day 8
    "network shape": ("in_partners_3d", "two_way_partners_3d", "max_shared_middles_in", "cycles3_3d"),
}
FEATURES = tuple(name for group in GROUPS.values() for name in group)  # the ONLY allowed model inputs
DAY6_FEATURES = FEATURES[:30]  # their fingerprints must never change
DAY7_FEATURES = FEATURES[:36]  # nor these (Day 6 plus Day 7)
KEY = ("node_id", "day")  # for joining only, never a model input

DATA_START = "2022-09-01"
FIRST_LEARN_DAY = "2022-09-03"  # Sep 1-2 lack a full history, so models do not learn from them
BUILT_PARTS = ("train", "validation")
BANK_COUNT_END = "2022-09-03"  # bank sizes are counted on transfers before this day (Sep 1-2)
BANK_BIN_EDGES = (10, 100, 1000)  # bins: 1-9, 10-99, 100-999, 1,000+ accounts
ALARM = 0.10  # a single feature scoring above this on TRAIN must be investigated
DEFAULT_DIR = Path("data") / "features"
DEFAULT_MANIFEST = Path("docs") / "feature_manifest.json"


class FeatureMismatch(Exception):
    """A saved feature file no longer matches the manifest."""


def fit_rates(con, **load) -> dict[str, float]:
    """{currency: value of one unit in US dollars}, learned from TRAIN rows only."""
    con.register("train_transactions", splits.load_split("train", **load)["transactions"])
    try:
        r = db.run(con, "features_fx_rates")
    finally:
        con.unregister("train_transactions")
    return {c: float(v) for c, v in zip(r["currency"], r["usd"])}


def size_bin(accounts: int) -> int:
    """1 for 1-9 accounts, 2 for 10-99, 3 for 100-999, 4 for 1,000 or more."""
    return 1 + sum(accounts >= edge for edge in BANK_BIN_EDGES)


def fit_bank_sizes(con, **load) -> pd.DataFrame:
    """bank, accounts, size_bin: accounts per bank, counted on Sep 1-2 only (a counting window)."""
    con.register("train_transactions", splits.load_split("train", **load)["transactions"])
    try:
        out = db.run(con, "features_bank_sizes", count_end=BANK_COUNT_END)
    finally:
        con.unregister("train_transactions")
    out["accounts"] = out["accounts"].astype("int64")
    out["size_bin"] = out["accounts"].map(size_bin).astype("int64")
    return out


def build_features(con, part: str, rates: dict[str, float], bank_sizes: pd.DataFrame, **load) -> pd.DataFrame:
    """node_id, day and the approved features for every account-day of `part`.

    Pass the saved TRAIN rates and bank sizes. load: out_dir, manifest_path, unlock_reason, log_path."""
    wanted = splits.load_split(part, **load)["account_days"]
    con.register("wanted_account_days", wanted)
    con.register("fx_rates", pd.DataFrame({"currency": list(rates), "usd": list(rates.values())}))
    con.register("bank_sizes", bank_sizes[["bank", "size_bin"]])
    try:
        out = db.run(con, "features_account_day", data_start=DATA_START)
    finally:
        for name in ("wanted_account_days", "fx_rates", "bank_sizes"):
            con.unregister(name)
    if len(out) != len(wanted):
        raise ValueError(f"{len(out)} rows for {len(wanted)} account-days: database and split differ")
    out[list(FEATURES)] = out[list(FEATURES)].astype("float64")  # one number type; empty = NaN
    _check_columns(out)
    return out


def _check_columns(frame: pd.DataFrame) -> None:
    if list(frame.columns) != [*KEY, *FEATURES]:
        extra = set(frame.columns) ^ {*KEY, *FEATURES}
        raise ValueError(f"columns are not exactly the approved list: {sorted(extra) or 'wrong order'}")


def _checksum(frame: pd.DataFrame, names=FEATURES) -> str:
    h = hashlib.sha256()
    h.update(frame["node_id"].to_numpy("int64").tobytes())
    h.update(frame["day"].to_numpy("datetime64[D]").astype("int64").tobytes())
    for name in names:
        h.update(name.encode())
        h.update(frame[name].to_numpy("float64").tobytes())
    return h.hexdigest()


def column_checksums(frame: pd.DataFrame) -> dict[str, str]:
    """One fingerprint per feature column, so a single changed column can be pointed at."""
    return {name: hashlib.sha256(frame[name].to_numpy("float64").tobytes()).hexdigest() for name in FEATURES}


def _banks_checksum(banks: pd.DataFrame) -> str:
    text = "\n".join(f"{b}|{a}|{s}" for b, a, s in zip(banks["bank"], banks["accounts"], banks["size_bin"]))
    return hashlib.sha256(text.encode()).hexdigest()


def _read(features_dir: str | Path, part: str) -> pd.DataFrame:
    return db.run(db.open_parquet({"features": Path(features_dir) / f"{part}.parquet"}), "features_load")


def save_features(con, frames: dict[str, pd.DataFrame], rates: dict[str, float], bank_sizes: pd.DataFrame,
                  split_checksum: str, features_dir: str | Path = DEFAULT_DIR, manifest_path: str | Path = DEFAULT_MANIFEST) -> dict:
    """Write one Parquet file per part plus the manifest (rates, feature list, checksums)."""
    if set(frames) != set(BUILT_PARTS):
        raise ValueError("only train and validation features are saved, always together")
    for frame in frames.values():
        _check_columns(frame)
    parts = {}
    for part in BUILT_PARTS:
        con.register("features_out", frames[part])
        try:
            db.export_parquet(con, "features_out", Path(features_dir) / f"{part}.parquet", ("features_out",))
        finally:
            con.unregister("features_out")
        saved = _read(features_dir, part)
        parts[part] = {"rows": len(frames[part]), "checksum": _checksum(saved),
                       "day6_checksum": _checksum(saved, DAY6_FEATURES),
                       "day7_checksum": _checksum(saved, DAY7_FEATURES), "column_checksums": column_checksums(saved)}
    con.register("bank_sizes_out", bank_sizes)
    try:
        db.export_parquet(con, "bank_sizes_out", Path(features_dir) / "bank_sizes.parquet", ("bank_sizes_out",))
    finally:
        con.unregister("bank_sizes_out")
    saved_banks = _read_banks(features_dir)
    manifest = {"split_checksum": split_checksum, "learned_from": "train rows only", "usd_rates": rates,
                "bank_sizes": {"counted_on": f"transfers before {BANK_COUNT_END} (Sep 1-2): a counting window, not training rows",
                               "bin_edges": list(BANK_BIN_EDGES), "banks": len(saved_banks),
                               "banks_per_bin": {str(k): int(v) for k, v in saved_banks["size_bin"].value_counts().sort_index().items()},
                               "checksum": _banks_checksum(saved_banks)},
                "first_learn_day": FIRST_LEARN_DAY, "features": list(FEATURES), "parts": parts}
    Path(manifest_path).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _read_banks(features_dir: str | Path) -> pd.DataFrame:
    con = db.open_parquet({"features": Path(features_dir) / "bank_sizes.parquet"})
    return db.run(con, "features_load_banks")


def load_bank_sizes(features_dir: str | Path = DEFAULT_DIR, manifest_path: str | Path = DEFAULT_MANIFEST) -> pd.DataFrame:
    """The saved bank sizes, after checking the checksum. Used unchanged for validation and test."""
    expected = json.loads(Path(manifest_path).read_text(encoding="utf-8"))["bank_sizes"]["checksum"]
    banks = _read_banks(features_dir)
    if _banks_checksum(banks) != expected:
        raise FeatureMismatch(f"saved bank sizes differ from {manifest_path}")
    return banks


def load_features(part: str, features_dir: str | Path = DEFAULT_DIR,
                  manifest_path: str | Path = DEFAULT_MANIFEST, short_history: bool = False) -> pd.DataFrame:
    """The saved features of train or validation, after checking the checksum.

    Train leaves out Sep 1-2 (no full history) unless short_history=True. Both models must use
    the same choice (CLAUDE.md, honest claims).
    """
    if part in splits.LOCKED_PARTS:
        raise splits.TestLocked(f"{part!r} features are never saved; they are built on Day 18")
    if part not in BUILT_PARTS:
        raise ValueError(f"part must be one of {BUILT_PARTS}")
    expected = json.loads(Path(manifest_path).read_text(encoding="utf-8"))["parts"][part]["checksum"]
    frame = _read(features_dir, part)
    _check_columns(frame)
    if _checksum(frame) != expected:
        raise FeatureMismatch(f"saved {part} features differ from {manifest_path}")
    if part == "train" and not short_history:
        frame = frame[frame["day"] >= FIRST_LEARN_DAY].reset_index(drop=True)
    return frame


def _alone(values, labels) -> tuple[float, float]:
    s = np.asarray(values, dtype="float64")
    s = np.where(np.isnan(s), np.nanmin(s) - 1, s)  # empty counts as the lowest value
    return metrics.pr_auc(labels, s), metrics.pr_auc(labels, -s)


def score_table(data: pd.DataFrame, names=FEATURES) -> pd.DataFrame:
    """PR-AUC of each feature alone in four views: all, no hubs, listed, unlisted.

    data needs the feature columns plus label, is_hub and listed (reporting columns, used here only).
    listed / unlisted keep the normal accounts and only the positives of that kind (no hubs)."""
    nohub = data[~data["is_hub"]]
    views = {"all": data, "no hubs": nohub,
             "listed": nohub[(nohub["label"] == 0) | nohub["listed"]],
             "unlisted": nohub[(nohub["label"] == 0) | ~nohub["listed"]]}
    rows = []
    for view, d in views.items():
        for name in names:
            high, low = _alone(d[name], d["label"].to_numpy())
            rows.append({"feature": name, "view": view, "positives": int(d["label"].sum()),
                         "base_rate": float(d["label"].mean()), "high_first": high, "low_first": low})
    return pd.DataFrame(rows)


def single_feature_scores(frame: pd.DataFrame, labels, alarm: float = ALARM) -> pd.DataFrame:
    """PR-AUC of each feature used alone, high-first and low-first (empty counts as lowest).

    For TRAIN only. A score above `alarm` is too good to be true until someone has explained it.
    """
    rows = []
    for name in (c for c in frame.columns if c not in KEY):
        high, low = _alone(frame[name], labels)
        rows.append({"feature": name, "pr_auc": high, "pr_auc_low_first": low, "alarm": max(high, low) > alarm})
    return pd.DataFrame(rows)


def daily_profile(frame: pd.DataFrame) -> pd.DataFrame:
    """Per feature and day: median, mean and share of empty values, to see drift."""
    long = frame.melt(id_vars=list(KEY), var_name="feature")
    g = long.groupby(["feature", "day"], sort=False)["value"]
    return g.agg(median="median", mean="mean", empty_share=lambda v: v.isna().mean()).reset_index()
