"""Day 3 labels: what MuleWatch predicts. Rules are in docs/label_definition.md.

Account label (main): per (account, calendar day). The account is scored on day D if it
sent or received at least one transaction that day; label = 1 if any of those transactions
is laundering. The label uses only rows of day D, so it cannot see later days.
Transaction label (secondary): the raw is_laundering flag, plus a typology tag for reporting.
Account key = (bank, account id). Duplicates are kept.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from mulewatch import db, patterns

HUB_BANK = "070"  # the 15 hub accounts of HI-Small (reporting tag only)
TABLES = ("accounts", "transaction_labels", "account_day_labels")
DEFAULT_OUT_DIR = Path("data") / "labels"


def laundering_tags(con: duckdb.DuckDBPyConnection, patterns_path: str | Path | None) -> pd.DataFrame:
    """(row_id, typology) for every laundering row; typology is missing if in no listed attempt.

    With no patterns file, every laundering row is untagged (so reported as UNLISTED).
    """
    rows = db.run(con, "labels_laundering_rows")
    if patterns_path is None:
        return rows[["row_id"]].assign(typology=None)
    listed = patterns.to_frame(patterns.parse_blocks(patterns_path))
    tagged = patterns.tag_laundering(rows.drop(columns="row_id"), listed)
    tagged["row_id"] = rows["row_id"].to_numpy()  # tag_laundering keeps the left row order
    return tagged[["row_id", "typology"]]


def build_labels(con: duckdb.DuckDBPyConnection, patterns_path: str | Path | None = None,
                 hub_bank: str = HUB_BANK) -> None:
    """Create the tables accounts, transaction_labels, account_day_labels in `con`."""
    tags = laundering_tags(con, patterns_path)
    con.register("laundering_tags", tags)
    try:
        db.run(con, "labels_accounts", hub_bank=hub_bank)
        db.run(con, "labels_transactions")
        db.run(con, "labels_account_day")
    finally:
        con.unregister("laundering_tags")


def save_labels(con: duckdb.DuckDBPyConnection, out_dir: str | Path = DEFAULT_OUT_DIR) -> list[Path]:
    """Write the three label tables as Parquet files in out_dir. Returns the paths."""
    paths = []
    for t in TABLES:
        p = Path(out_dir) / f"{t}.parquet"
        db.export_parquet(con, t, p, TABLES)
        paths.append(p)
    return paths
