"""All DuckDB access for MuleWatch lives here. SQL lives in mulewatch/sql/*.sql."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

SQL_DIR = Path(__file__).parent / "sql"
DEFAULT_DB_PATH = Path("data") / "mulewatch.duckdb"  # data/ is gitignored


def connect(path: str | Path = DEFAULT_DB_PATH, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Open (or create) the DuckDB file. Use ':memory:' for tests."""
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(path), read_only=read_only)


def read_sql(name: str) -> str:
    """Return the text of mulewatch/sql/<name>.sql."""
    return (SQL_DIR / f"{name}.sql").read_text(encoding="utf-8")


def run(con: duckdb.DuckDBPyConnection, name: str, **params: object) -> pd.DataFrame:
    """Run one named SQL file (a single statement) and return the result as a DataFrame."""
    cur = con.execute(read_sql(name), params or None)
    return cur.df() if cur.description else pd.DataFrame()


def load_transactions(con: duckdb.DuckDBPyConnection, csv_path: str | Path) -> int:
    """(Re)create the `transactions` table from the raw CSV. Returns the row count."""
    run(con, "load_transactions", csv_path=str(csv_path))
    return int(run(con, "row_count")["n_rows"].iloc[0])
