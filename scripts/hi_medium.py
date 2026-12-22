"""HI-Medium, the final test of release 2 (docs/hi_medium_recipe.md). The labels of Sep 12-16 are never loaded.

  python scripts/hi_medium.py check-small    the same code on HI-Small must give the release 2 rows of Sep 8
  python scripts/hi_medium.py load           CSV -> data/hi_medium.duckdb, checked against Kaggle's description
  python scripts/hi_medium.py sep9           transfer counts of Sep 9 beside other days, no labels
  python scripts/hi_medium.py build          one day at a time, Sep 3-11 -> data/hi_medium/
"""

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from mulewatch import db, features, partners, sealed  # noqa: E402

RAW, OUT, DB = ROOT / "data" / "raw" / "hi_medium", ROOT / "data" / "hi_medium", ROOT / "data" / "hi_medium.duckdb"
CSV, PATTERNS = RAW / "HI-Medium_Trans.csv", RAW / "HI-Medium_Patterns.txt"
MANIFEST = ROOT / "docs" / "hi_medium_manifest.json"
SMALL = ROOT / "data" / "release2_check"
# Kaggle's description, read 2026-12-22: exact bytes, and counts with the size of its own rounding.
BYTES = {CSV.name: 3_031_783_420, PATTERNS.name: 2_279_574}
DESCRIBED = {"transfers": (32_000_000, 500_000), "accounts": (2_077_000, 500), "laundering": (35_000, 500)}
SMALL_PLAN = sealed.Plan(("2022-09-03", "2022-09-07"), ("2022-09-08", "2022-09-08"), ("2022-09-09", "2022-09-08"))  # nothing after Sep 8


def outside(got: int, name: str) -> bool:
    """More than 1% away from the description, beyond Kaggle's rounding (the recipe's stop rule)."""
    want, rounding = DESCRIBED[name]
    return abs(got - want) > rounding + 0.01 * want


def save_manifest(**facts) -> None:
    old = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
    MANIFEST.write_text(json.dumps(old | facts, indent=2) + "\n", encoding="utf-8", newline="\n")


def load() -> int:
    for f in (CSV, PATTERNS):
        if f.stat().st_size != BYTES[f.name]:
            sys.exit(f"STOP: {f.name} has {f.stat().st_size:,} bytes, expected {BYTES[f.name]:,}")
    header = CSV.open(encoding="utf-8").readline().strip()
    small = (ROOT / "data" / "raw" / "HI-Small_Trans.csv").open(encoding="utf-8").readline().strip()
    if header != small:
        sys.exit(f"STOP: the columns differ from HI-Small: {header}")
    t = time.time()
    con = db.connect(DB)
    sealed.tune(con, OUT / "spill", memory="4GB")
    counts = sealed.load(con, CSV, PATTERNS, sealed.HI_MEDIUM)
    counts["accounts"] = int(con.execute("SELECT count(*) FROM accounts").fetchone()[0])
    print("counts", counts, f"{time.time() - t:.0f}s", flush=True)
    per_day = con.execute("SELECT CAST(ts AS DATE)::VARCHAR AS day, count(*) AS n FROM transactions GROUP BY 1 ORDER BY 1").df()
    print(per_day.to_string(index=False))
    empty = con.execute("SELECT " + ", ".join(f"count(*) - count({c}) AS {c}" for c in (
        "ts", "from_bank", "from_account", "to_bank", "to_account", "amount_received", "receiving_currency", "amount_paid",
        "payment_currency", "payment_format")) + " FROM transactions").df().iloc[0].astype(int).to_dict()
    const = sealed.learn_constants(con, sealed.HI_MEDIUM)
    busy = const["busy_accounts"]
    between = int(((busy["busiest"] > 40) & (busy["busiest"] <= 200)).sum())
    print(f"hubs {len(const['hubs'])}, busiest days {busy['busiest'].head(5).tolist()}; accounts between 40 and 200: {between}")
    print("rates", {k: round(v, 5) for k, v in const["rates"].items()})
    bad = [k for k in DESCRIBED if outside(counts[k], k)]
    if any(empty.values()):
        bad.append(f"empty values {empty}")
    if not 0 < len(const["hubs"]) <= counts["accounts"] / 1000:
        bad.append("hub rule")
    save_manifest(source="Kaggle ealtman2019/ibm-transactions-for-anti-money-laundering-aml, version 8, downloaded 2026-12-22",
                  files={f.name: {"bytes": f.stat().st_size, "sha256": hashlib.file_digest(f.open("rb"), "sha256").hexdigest()} for f in (CSV, PATTERNS)},
                  counts=counts, transfers_per_day=dict(zip(per_day["day"], per_day["n"].astype(int).tolist())), empty_values=empty,
                  hubs=len(const["hubs"]), hub_busiest_day_lowest=int(busy.loc[busy["busiest"] > 200, "busiest"].min()) if const["hubs"] else None,
                  accounts_between_40_and_200=between, usd_rates=const["rates"], sealed_from=sealed.HI_MEDIUM.test[0],
                  recipe_commit=subprocess.run(["git", "rev-list", "-n1", "hi-medium-recipe"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
    print("STOP: " + ", ".join(bad) if bad else "matches the description")
    return int(bool(bad))


def build() -> int:
    con = db.connect(DB)
    sealed.tune(con, OUT / "spill", memory="4GB")
    sealed.check_sealed(con, sealed.HI_MEDIUM)
    for day in sealed.HI_MEDIUM.days("learn") + sealed.HI_MEDIUM.days("setup"):
        if (OUT / f"truth_{day}.parquet").exists():  # written last, so the day is complete
            continue
        t = time.time()
        print(sealed.build_day(con, day, sealed.HI_MEDIUM, OUT), f"{time.time() - t:.0f}s", flush=True)
    return 0


def sep9() -> int:
    """Why does Sep 9 have more transfers? Counts only, no labels, and no test day (Sep 2 and 9 are Fridays)."""
    con = db.connect(DB, read_only=True)
    t = con.execute("SELECT CAST(ts AS DATE)::VARCHAR AS day, dayname(ts) AS weekday, payment_format, count(*) AS transfers, "
                    "count(*) FILTER (from_bank = to_bank AND from_account = to_account) AS to_itself, "
                    "count(DISTINCT from_bank || '|' || from_account) AS senders FROM transactions "
                    "WHERE CAST(ts AS DATE) IN (DATE '2022-09-02', DATE '2022-09-07', DATE '2022-09-08', DATE '2022-09-09') "
                    "GROUP BY 1, 2, 3 ORDER BY 1, 3").df()
    t.to_csv(ROOT / "docs" / "results" / "hi_medium_sep9.csv", index=False, lineterminator="\n")
    print(t.pivot(index="payment_format", columns="day", values="transfers").to_string())
    print(t.groupby(["day", "weekday"])[["transfers", "to_itself"]].sum().to_string())
    return 0


def check_small() -> int:
    """Everything the loader makes for HI-Small Sep 8 equals what release 2 already used."""
    SMALL.mkdir(parents=True, exist_ok=True)
    con = db.connect(":memory:")
    sealed.tune(con, SMALL / "spill", memory="4GB")
    sealed.load(con, ROOT / "data" / "raw" / "HI-Small_Trans.csv", ROOT / "data" / "raw" / "HI-Small_Patterns.txt", SMALL_PLAN)
    const = sealed.learn_constants(con, SMALL_PLAN)
    meta = json.loads((ROOT / "data" / "release2" / "meta_2022-09-08.json").read_text(encoding="utf-8"))
    ok = const["hubs"] == meta["hubs"] and const["rates"] == meta["rates"]
    print("hubs and rates equal:", ok)
    read = lambda f, where="": db.connect(":memory:").execute(f"SELECT * FROM read_parquet('{f.as_posix()}') {where}").df()
    for day in ("2022-09-03", "2022-09-08"):
        t = time.time()
        sealed.build_day(con, day, SMALL_PLAN, SMALL)
        for what, columns in (("rows", ["node_id", *features.FEATURES, *partners.COLUMNS]), ("truth", ["node_id", "label", "listed"])):
            new = read(SMALL / f"{what}_{day}.parquet")
            old = read(ROOT / "data" / "release2" / f"{what}_2022-09-08.parquet", f"WHERE day = TIMESTAMP '{day}' ORDER BY node_id")
            differ = [c for c in columns if len(new) != len(old) or not (new[c].eq(old[c]) | (new[c].isna() & old[c].isna())).all()]
            ok &= not differ
            print(day, what, len(new), "rows; columns that differ:", differ or "none", f"{time.time() - t:.0f}s", flush=True)
    print("SAME" if ok else "DIFFERENT")
    return int(not ok)


if __name__ == "__main__":
    todo = {"check-small": check_small, "load": load, "build": build, "sep9": sep9}
    if len(sys.argv) != 2 or sys.argv[1] not in todo:
        sys.exit(__doc__)
    sys.exit(todo[sys.argv[1]]())
