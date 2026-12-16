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


def export_parquet(con: duckdb.DuckDBPyConnection, table: str, path: str | Path,
                   allowed: tuple[str, ...]) -> None:
    """Write one table to a Parquet file. `table` must be one of `allowed` (never user text)."""
    if table not in allowed:
        raise ValueError(f"table {table!r} is not in the allowed list {allowed}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con.execute(read_sql("labels_export").format(table=table), {"path": str(path)})


def run_arrays(con: duckdb.DuckDBPyConnection, name: str, **params: object) -> dict:
    """Run one named SQL file and return its columns as arrays (used to fingerprint big tables)."""
    return con.execute(read_sql(name), params or None).fetchnumpy()


def open_parquet(files: dict[str, str | Path]) -> duckdb.DuckDBPyConnection:
    """A fresh in-memory connection with one view per Parquet file: {view name: file path}."""
    con = duckdb.connect(":memory:")
    for view, path in files.items():
        if not view.isidentifier():
            raise ValueError(f"bad view name {view!r}")
        quoted = Path(path).as_posix().replace("'", "''")  # a view cannot take a bound parameter
        con.execute(f"CREATE VIEW {view} AS SELECT * FROM read_parquet('{quoted}')")
    return con
