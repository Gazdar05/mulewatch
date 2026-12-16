"""Day 4: the temporal split. Rules are in docs/split_definition.md.

Whole calendar days only, so every cut is at midnight and nothing is shuffled:
    train      Sep 1-6    the model learns from these rows
    validation Sep 7-8    settings are tuned on these rows
    test       Sep 9-10   the final exam; opened once (see load_split)
    stress     Sep 11-18  the sparse tail; reported separately, never in the main score
Accounts are NOT split (the same account appears in every part); transactions and
account-days are. Both the tree model and the GNN load the saved files, never re-split.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from mulewatch import db, patterns

TRAIN_END, VAL_END, TEST_END = "2022-09-06", "2022-09-08", "2022-09-10"
PARTS = ("train", "validation", "test", "stress")
LOCKED_PARTS = ("test", "stress")
TABLES = ("split_days", "split_transactions", "split_account_days", "split_positive_overlap")
DEFAULT_OUT_DIR = Path("data") / "splits"
DEFAULT_MANIFEST = Path("docs") / "split_manifest.json"
DEFAULT_UNLOCK_LOG = Path("docs") / "test_unlock_log.md"
_LOG_HEADER = ("# Test unlock log\n\nEvery time the locked test (or stress) rows are loaded, "
               "one line is added here. The plan is to open the test once, on Day 18.\n\n")


class SplitMismatch(Exception):
    """The saved split no longer matches its manifest."""


class TestLocked(PermissionError):
    """Locked rows were requested without a reason."""
    __test__ = False  # not a pytest test class


def laundering_attempts(con, patterns_path: str | Path) -> pd.DataFrame:
    """(row_id, attempt_id) for laundering rows that belong to a listed attempt."""
    rows = db.run(con, "labels_laundering_rows")
    listed = patterns.to_frame(patterns.parse_blocks(patterns_path))
    tagged = patterns.tag_laundering(rows.drop(columns="row_id"), listed)
    tagged["row_id"] = rows["row_id"].to_numpy()  # tag_laundering keeps the left row order
    out = tagged[["row_id", "attempt_id"]].dropna()
    return out.astype({"row_id": "int64", "attempt_id": "int64"})


def build_splits(con, patterns_path: str | Path, train_end: str = TRAIN_END,
                 val_end: str = VAL_END, test_end: str = TEST_END) -> None:
    """Create the split tables in `con`. Needs the Day 3 label tables to exist already."""
    if not (train_end < val_end < test_end):  # ISO dates compare correctly as text
        raise ValueError("cut days must be strictly increasing: train_end < val_end < test_end")
    attempts = laundering_attempts(con, patterns_path)
    con.register("laundering_attempts", attempts)
    try:
        db.run(con, "splits_days", train_end=train_end, val_end=val_end, test_end=test_end)
        db.run(con, "splits_transactions")
        db.run(con, "splits_account_days")
        db.run(con, "splits_positive_overlap")
    finally:
        con.unregister("laundering_attempts")


def save_splits(con, out_dir: str | Path = DEFAULT_OUT_DIR) -> list[Path]:
    """Write the split tables as Parquet files in out_dir. Returns the paths."""
    paths = []
    for t in TABLES:
        p = Path(out_dir) / f"{t}.parquet"
        db.export_parquet(con, t, p, TABLES)
        paths.append(p)
    return paths


def fingerprint(con) -> dict[str, str]:
    """SHA-256 of the split as sorted numbers (not file bytes), so only a real change shows."""
    out = {}
    for key, sql in (("transactions", "splits_fingerprint_transactions"),
                     ("account_days", "splits_fingerprint_account_days")):
        h = hashlib.sha256(f"mulewatch-split-v1:{key}".encode())
        for name, arr in db.run_arrays(con, sql).items():
            h.update(name.encode())
            h.update(arr.astype("<i8").tobytes())
        out[key] = h.hexdigest()
    return out


def summary(con) -> pd.DataFrame:
    """Counts per part (all counts, no model results)."""
    return db.run(con, "splits_summary")


def manifest(con) -> dict:
    """What is committed to git: cut days, counts per part and the checksums."""
    s = summary(con)
    return {"cut_days": {"train_end": TRAIN_END, "validation_end": VAL_END, "test_end": TEST_END},
            "parts": {r["part"]: {k: (int(v) if k not in ("part", "first_day", "last_day") else v)
                                  for k, v in r.items() if k != "part"}
                      for r in s.to_dict("records")},
            "fingerprint": fingerprint(con)}


def write_manifest(con, path: str | Path = DEFAULT_MANIFEST) -> dict:
    m = manifest(con)
    Path(path).write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
    return m


def _files_con(out_dir: str | Path):
    return db.open_parquet({t: Path(out_dir) / f"{t}.parquet" for t in TABLES})


def verify(out_dir: str | Path = DEFAULT_OUT_DIR, manifest_path: str | Path = DEFAULT_MANIFEST) -> dict:
    """Recompute the checksums from the saved Parquet files and compare with the manifest."""
    expected = json.loads(Path(manifest_path).read_text(encoding="utf-8"))["fingerprint"]
    got = fingerprint(_files_con(out_dir))
    if got != expected:
        raise SplitMismatch(f"saved split differs from {manifest_path}: {got} vs {expected}")
    return got


def load_split(part: str, out_dir: str | Path = DEFAULT_OUT_DIR,
               manifest_path: str | Path = DEFAULT_MANIFEST, unlock_reason: str | None = None,
               log_path: str | Path = DEFAULT_UNLOCK_LOG) -> dict[str, pd.DataFrame]:
    """Load one part: {'transactions': row_id, 'account_days': node_id, day}.

    Always checks the checksum first. 'test' and 'stress' need a non-empty unlock_reason,
    and every unlock adds a line to the log, so an accidental early look cannot go unseen.
    """
    if part not in PARTS:
        raise ValueError(f"part must be one of {PARTS}")
    fp = verify(out_dir, manifest_path)
    if part in LOCKED_PARTS:
        if not (unlock_reason and unlock_reason.strip()):
            raise TestLocked(f"{part!r} is locked: pass unlock_reason to open it (it is logged)")
        log = Path(log_path)
        if not log.exists():
            log.write_text(_LOG_HEADER, encoding="utf-8")
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        with log.open("a", encoding="utf-8") as f:
            f.write(f"- {stamp} | {part} | {unlock_reason.strip()} | checksum {fp['transactions'][:12]}\n")
    con = _files_con(out_dir)
    return {"transactions": db.run(con, "splits_load_transactions", part=part),
            "account_days": db.run(con, "splits_load_account_days", part=part)}
