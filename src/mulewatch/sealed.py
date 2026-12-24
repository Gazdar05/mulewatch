"""HI-Medium: load, seal the test labels, and build one day at a time (docs/hi_medium_recipe.md).

The dates live in a Plan, so the same code runs on HI-Small, where it must give the tables and columns release 2
already has (scripts/hi_medium.py check-small). Differences from folds.py are only about size: everything is done
per day inside DuckDB, which writes to disk when memory is short. Meaning and formulas are the same SQL files.

The labels of the test days are not in the database at all. A test day is refused until its opening is logged, and
refused again for good once its result file exists: the days open once.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from mulewatch import db, features, folds, graph, labels, partners, trees


class Sealed(PermissionError):
    """A test day was asked for before its approved opening."""


@dataclass(frozen=True)
class Plan:
    learn: tuple[str, str]
    setup: tuple[str, str]
    test: tuple[str, str]
    opening_log: str = ""
    history_from: str = features.DATA_START
    bank_count_end: str = features.BANK_COUNT_END
    rates_before: str = ""  # currency rates from days before this one; empty: the whole learning period
    seal: str = ""  # labels are never loaded from this day on; empty: from the first test day
    result: str = ""  # the result file of the one opening; once it exists the test days are closed for good
    loaded_until: str = ""  # first day that is left out of the database; empty: the day after the test

    @property
    def learned_before(self) -> pd.Timestamp:
        """Rates and hubs come from days before this one."""
        return pd.Timestamp(self.learn[1]) + pd.Timedelta(days=1)

    @property
    def end(self) -> pd.Timestamp:
        return pd.Timestamp(self.loaded_until) if self.loaded_until else pd.Timestamp(self.test[1]) + pd.Timedelta(days=1)

    @property
    def test_end(self) -> pd.Timestamp:
        """The day after the last test day. An opening reads labels up to here, never up to `end`: a later block stays sealed."""
        return pd.Timestamp(self.test[1]) + pd.Timedelta(days=1)

    @property
    def sealed_from(self) -> pd.Timestamp:
        return pd.Timestamp(self.seal or self.test[0])

    def days(self, part: str) -> list[str]:
        return [str(d.date()) for d in pd.date_range(*getattr(self, part))]

    def check(self, day) -> pd.Timestamp:
        """A day that may be built now. Test days need a line in the opening log and no result yet."""
        name = str(pd.Timestamp(day).date())
        if name in self.days("test"):
            log = Path(self.opening_log)
            if not (self.opening_log and log.exists() and any(s.startswith("- ") for s in log.read_text(encoding="utf-8").splitlines())):
                raise Sealed(f"{name} is a test day: its opening is not logged")
            if self.result and Path(self.result).exists():
                raise Sealed(f"{name} was opened once and has its result: it is closed for good")
        elif name not in self.days("learn") + self.days("setup"):
            raise Sealed(f"{name} is not a day of this plan")
        return pd.Timestamp(day)


HI_MEDIUM = Plan(("2022-09-03", "2022-09-08"), ("2022-09-09", "2022-09-11"), ("2022-09-12", "2022-09-16"),
                 opening_log=str(Path(__file__).resolve().parents[2] / "docs" / "hi_medium_opening_log.md"),
                 result=str(Path(__file__).resolve().parents[2] / "docs" / "results" / "hi_medium_test_runs.csv"))
# docs/hi_large_recipe.md. Test A only: the days of test B (Oct 24 - Nov 4) are in no plan, so nothing can build them.
HI_LARGE = Plan(("2022-08-08", "2022-09-18"), ("2022-09-19", "2022-09-18"), ("2022-09-26", "2022-10-16"), history_from="2022-08-01",
                opening_log=str(Path(__file__).resolve().parents[2] / "docs" / "hi_large_opening_log.md"),
                result=str(Path(__file__).resolve().parents[2] / "docs" / "results" / "hi_large_test_runs.csv"),
                bank_count_end="2022-08-08", rates_before="2022-08-08", seal="2022-09-19", loaded_until="2022-11-05")


def tune(con, spill: Path, memory: str = "6GB", threads: int = 6) -> None:
    """Keep DuckDB inside the laptop's memory; what does not fit goes to disk."""
    spill.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET memory_limit = '{memory}'")
    con.execute(f"SET temp_directory = '{spill.as_posix()}'")
    con.execute(f"SET threads = {threads}")


def load(con, csv_path, patterns_path, plan: Plan) -> dict:
    """Create transactions, accounts and transaction_labels. Returns the allowed whole-file counts."""
    db.run(con, "load_sealed", csv_path=str(csv_path), sealed_from=str(plan.sealed_from.date()), end=str(plan.end))
    counts = db.run(con, "load_sealed_counts", csv_path=str(csv_path), end=str(plan.end)).iloc[0].astype(int).to_dict()
    tags = labels.laundering_tags(con, patterns_path)  # reads laundering rows with a label, so no sealed day
    con.register("laundering_tags", tags)
    try:
        db.run(con, "labels_accounts", hub_bank="")  # hubs come from behaviour (find_hubs), not from a bank id
        db.run(con, "labels_transactions")
    finally:
        con.unregister("laundering_tags")
    check_sealed(con, plan)
    return counts


def check_sealed(con, plan: Plan) -> None:
    """No label and no pattern tag from the seal on."""
    for table, column in (("transactions", "is_laundering"), ("transaction_labels", "label"), ("transaction_labels", "typology")):
        n = con.execute(f"SELECT count(*) FROM {table} WHERE ts >= CAST(? AS TIMESTAMP) AND {column} IS NOT NULL", [str(plan.sealed_from)]).fetchone()[0]
        if n:
            raise Sealed(f"{n} rows of {table}.{column} show sealed labels")


def learn_constants(con, plan: Plan) -> dict:
    """Currency rates, bank sizes and hubs, from the learning period only. Saved as tables for the day builds."""
    con.execute("CREATE OR REPLACE TEMP VIEW train_transactions AS SELECT row_id FROM transactions "
                f"WHERE ts < TIMESTAMP '{pd.Timestamp(plan.rates_before or plan.learned_before)}'")
    rates = db.run(con, "features_fx_rates")[["currency", "usd"]]
    banks = db.run(con, "features_bank_sizes", count_end=plan.bank_count_end)
    banks["size_bin"] = banks["accounts"].astype("int64").map(features.size_bin).astype("int64")
    con.register("rates_frame", rates)
    con.register("banks_frame", banks[["bank", "size_bin"]])
    con.execute("CREATE OR REPLACE TABLE fx_rates AS SELECT * FROM rates_frame")
    con.execute("CREATE OR REPLACE TABLE bank_sizes AS SELECT * FROM banks_frame")
    sent = con.execute("SELECT node_id, max(n) AS busiest FROM (SELECT from_node AS node_id, CAST(ts AS DATE) AS d, count(*) AS n "
                       "FROM transaction_labels WHERE from_node <> to_node AND ts < CAST(? AS TIMESTAMP) GROUP BY 1, 2) GROUP BY 1 "
                       "HAVING max(n) > 40 ORDER BY 2 DESC", [str(plan.learned_before)]).df()
    hubs = sorted(sent.loc[sent["busiest"] > folds.HUB_SENT_A_DAY, "node_id"].astype(int))
    con.register("hubs_frame", pd.DataFrame({"node_id": pd.Series(hubs, dtype="int64")}))
    con.execute("CREATE OR REPLACE TABLE hubs AS SELECT * FROM hubs_frame")
    return {"rates": dict(zip(rates["currency"], rates["usd"].astype(float))), "hubs": hubs, "busy_accounts": sent}


def blind_copy(con, day, folder: Path):
    """A new database for the leak check: the same transfers up to the end of `day`, no label or pattern tag at all, and
    nothing later. build_day must give exactly the same inputs from it (tests/test_blind_build.py)."""
    end, folder = pd.Timestamp(day) + pd.Timedelta(days=1), Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    new = db.connect(":memory:")
    tune(new, folder / "spill", memory="4GB")
    hidden = {"transactions": ("is_laundering",), "transaction_labels": ("label", "typology")}
    for table in ("transactions", "transaction_labels", "accounts", "fx_rates", "bank_sizes", "hubs"):
        kinds = {r[0]: r[1] for r in con.execute(f"DESCRIBE {table}").fetchall()}
        columns = ", ".join(f"NULL::{kinds[c]} AS {c}" if c in hidden.get(table, ()) else c for c in kinds)
        where = f" WHERE ts < TIMESTAMP '{end}'" if table in hidden else ""
        file = folder / f"blind_{table}.parquet"
        con.execute(f"COPY (SELECT {columns} FROM {table}{where}) TO '{file.as_posix()}' (FORMAT parquet)")
        new.execute(f"CREATE TABLE {table} AS SELECT * FROM read_parquet('{file.as_posix()}')")
        file.unlink()
    return new


def build_day(con, day, plan: Plan, out: Path) -> dict:
    """rows_<day>, edges_<day> (that day's own transfers) and truth_<day> as Parquet files in `out`."""
    day = plan.check(day)
    name, end = str(day.date()), day + pd.Timedelta(days=1)
    out.mkdir(parents=True, exist_ok=True)
    first = day - pd.Timedelta(days=graph.WINDOW - 1)
    span = f"ts >= TIMESTAMP '{first}' AND ts < TIMESTAMP '{end}'"
    con.execute("CREATE OR REPLACE TEMP TABLE wanted_account_days AS SELECT DISTINCT node_id, "
                f"TIMESTAMP '{day}' AS day FROM (SELECT from_node AS node_id, ts FROM transaction_labels UNION ALL "
                f"SELECT to_node, ts FROM transaction_labels) WHERE ts >= TIMESTAMP '{day}' AND ts < TIMESTAMP '{end}'")
    con.execute(f"CREATE OR REPLACE TEMP VIEW part_rows AS SELECT row_id FROM transactions WHERE {span}")
    con.execute("CREATE OR REPLACE TEMP TABLE window_edges AS " + db.read_sql("graph_edges").rstrip().rstrip(";"))
    sql = db.read_sql("features_account_day").rstrip().rstrip(";")
    con.execute(f"CREATE OR REPLACE TEMP TABLE own_rows AS {sql}", {"data_start": plan.history_from})
    con.execute("CREATE OR REPLACE TEMP VIEW day_rows AS SELECT * FROM own_rows")
    low, high = con.execute("SELECT min(t), max(t) FROM window_edges").fetchone()
    k = graph.day_index(day)
    if low < (k - graph.WINDOW + 1) * graph.DAY_MINUTES or high >= (k + 1) * graph.DAY_MINUTES:
        raise ValueError(f"a transfer lies outside the 3 days up to {name}")
    threads = con.execute("SELECT current_setting('threads')").fetchone()[0]
    con.execute("SET threads = 1")  # the same order of adding every time, as in folds.py
    try:
        con.execute("CREATE OR REPLACE TEMP TABLE partner_rows AS " + db.read_sql("partner_columns").rstrip().rstrip(";"))
    finally:
        con.execute(f"SET threads = {threads}")
    n_rows, n_wanted = (con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in ("own_rows", "wanted_account_days"))
    if n_rows != n_wanted:
        raise ValueError(f"{name}: {n_rows} feature rows for {n_wanted} active accounts")
    cols = ", ".join([f"o.{c}::DOUBLE AS {c}" for c in features.FEATURES] + [f"p.{c}::DOUBLE AS {c}" for c in partners.COLUMNS])
    save = lambda q, what: con.execute(f"COPY ({q}) TO '{(out / f'{what}_{name}.parquet').as_posix()}' (FORMAT parquet)")
    save(f"SELECT o.node_id, o.day, {cols} FROM own_rows o LEFT JOIN partner_rows p USING (node_id) ORDER BY o.node_id", "rows")
    save(f"SELECT {', '.join(graph.EDGE_COLUMNS)} FROM window_edges WHERE t >= {k * graph.DAY_MINUTES} ORDER BY t, row_id", "edges")
    save(db.read_sql("day_truth").rstrip().rstrip(";").replace("$day", f"'{day}'"), "truth")
    info = {"day": name, "accounts": n_rows, "window_transfers": con.execute("SELECT count(*) FROM window_edges").fetchone()[0]}
    for t in ("own_rows", "partner_rows", "window_edges", "wanted_account_days"):
        con.execute(f"DROP VIEW IF EXISTS day_rows; DROP TABLE IF EXISTS {t}")
    return info


assert set(trees.ALLOWED) == {*features.FEATURES, *partners.COLUMNS}
