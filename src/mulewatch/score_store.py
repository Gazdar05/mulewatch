"""Saved scores of the three frozen models for Sep 3-8 (Day 20), for the service and the drift check.

One row per account-day: node_id, day, sample, and one score column per model. No label, ever.

- Sep 3-6 are the days all three models were fitted on: their scores are IN-SAMPLE and must never be
  quoted as results (the column `sample` says so on every row).
- Sep 7-8 are validation: the same scores as the frozen validation checksums in the model manifests.
- No other day can enter the store. Sep 1-2 were never learned from or scored; Sep 9-18 (test and
  stress) stay closed for good after the one Day 18 opening.
The file lives in data/scores/ (gitignored, it holds account ids); its checksum is in
docs/score_store_manifest.json.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd

from . import db, model

MODELS = ("score_gnn", "score_tree_v1", "score_tree_v2")
MANIFESTS = {"score_gnn": "docs/gnn_manifest.json", "score_tree_v1": "docs/model_manifest.json",
             "score_tree_v2": "docs/tree_v2_manifest.json"}
COLUMNS = ["node_id", "day", "sample", *MODELS]
IN_SAMPLE_DAYS = ("2022-09-03", "2022-09-04", "2022-09-05", "2022-09-06")
VALIDATION_DAYS = ("2022-09-07", "2022-09-08")
STORE_FILE = "data/scores/scores_sep03_sep08.parquet"
WARNING = ("Scores on Sep 3-6 are IN-SAMPLE: all three models were fitted on those days, so they are "
           "flattering and are never a result. Only Sep 7-8 (validation) scores match a reported number.")
LABEL_LIKE = re.compile(r"label|laundering|typology|positive|pattern|role", re.I)


class OutsideStore(ValueError):
    """A day that may not enter the store."""


class StoreMismatch(ValueError):
    """The saved file is not the one the manifest describes."""


def sample_label(day) -> str:
    d = pd.Timestamp(day).strftime("%Y-%m-%d")
    if d in IN_SAMPLE_DAYS:
        return "in-sample"
    if d in VALIDATION_DAYS:
        return "validation"
    raise OutsideStore(f"{d} is not in the score store (Sep 3-8 only; test and stress stay closed)")


def assemble(scores: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """{model column: node_id, day, score} -> one wide frame, every row labelled."""
    if set(scores) != set(MODELS):
        raise ValueError(f"need exactly the models {MODELS}")
    keys = None
    for name, s in scores.items():
        bad = [c for c in s.columns if LABEL_LIKE.search(str(c))]
        if bad:
            raise ValueError(f"{name}: label-like column(s) {bad} may not enter the store")
        if s.duplicated(["node_id", "day"]).any():
            raise ValueError(f"{name}: duplicate account-days")
        k = set(zip(s["node_id"], pd.to_datetime(s["day"])))
        if keys is not None and k != keys:
            raise ValueError("the models do not score the same account-days")
        keys = k
    frame = None
    for name in MODELS:
        s = scores[name][["node_id", "day", "score"]].rename(columns={"score": name})
        frame = s if frame is None else frame.merge(s, on=["node_id", "day"], how="inner")
    frame["sample"] = [sample_label(d) for d in frame["day"]]
    return frame[COLUMNS].sort_values(["day", "node_id"]).reset_index(drop=True)


def checksum(frame: pd.DataFrame) -> str:
    s = frame.sort_values(["day", "node_id"])
    h = hashlib.sha256()
    h.update(s["node_id"].to_numpy().astype("int64").tobytes())
    h.update(pd.to_datetime(s["day"]).dt.strftime("%Y-%m-%d").str.cat(sep=",").encode())
    h.update(s["sample"].str.cat(sep=",").encode())
    for name in MODELS:
        h.update(s[name].to_numpy().astype("float64").tobytes())
    return h.hexdigest()


def model_checksums(frame: pd.DataFrame, sample: str) -> dict[str, str]:
    """The frozen per-model formula (model.score_checksum) on the rows of one sample."""
    part = frame[frame["sample"] == sample]
    return {name: model.score_checksum(part[["node_id", "day"]].assign(score=part[name])) for name in MODELS}


def read_is_logged(log_text: str) -> bool:
    """True once docs/validation_use_log.md has a numbered row for the Day 20 read."""
    return any(re.match(r"\| \d+ \| [^|]+ \| Day 20\b", line) for line in log_text.splitlines())


def save(frame: pd.DataFrame, path: str | Path, manifest_path: str | Path, extra: dict | None = None) -> dict:
    con = db.open_parquet({})
    con.register("scores_out", frame)
    try:
        db.export_parquet(con, "scores_out", path, ("scores_out",))
    finally:
        con.unregister("scores_out")
    days = pd.to_datetime(frame["day"]).dt.strftime("%Y-%m-%d")
    man = {"warning": WARNING, "file": Path(path).as_posix().split("/mulewatch/")[-1], "columns": COLUMNS,
           "day_dtype": str(frame["day"].dtype), "checksum": checksum(frame), "rows": len(frame),
           "rows_per_day": {d: int(n) for d, n in days.value_counts().sort_index().items()},
           "in_sample_days": list(IN_SAMPLE_DAYS), "validation_days": list(VALIDATION_DAYS)} | (extra or {})
    Path(manifest_path).write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8", newline="\n")
    return man


def load(path: str | Path, manifest_path: str | Path) -> pd.DataFrame:
    man = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    con = db.open_parquet({"scores": path})
    frame = con.execute("SELECT * FROM scores ORDER BY day, node_id").df()
    frame["day"] = frame["day"].astype(man["day_dtype"])
    if list(frame.columns) != COLUMNS or checksum(frame) != man["checksum"]:
        raise StoreMismatch(f"{path} is not the file described in {manifest_path}")
    for d in frame["day"].unique():
        sample_label(d)
    return frame
