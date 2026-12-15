"""Day 1: load HI-Small into DuckDB and print every validation result.

Usage: python -I scripts/validate_hi_small.py <Trans.csv> <Patterns.txt> [db_path]
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # -I drops cwd from path

from mulewatch import db, patterns  # noqa: E402

pd.set_option("display.width", 200, "display.max_columns", 50, "display.max_rows", 100)

csv_path, pat_path = sys.argv[1], sys.argv[2]
db_path = sys.argv[3] if len(sys.argv) > 3 else db.DEFAULT_DB_PATH

con = db.connect(db_path)
n = db.load_transactions(con, csv_path)
print(f"Loaded {n:,} rows into transactions\n")

for q in ["describe", "row_count", "null_counts", "label_counts", "duplicates",
          "duplicates_by_label", "timestamps", "timestamps_order", "entity_counts",
          "amount_checks", "categoricals"]:
    print(f"== {q} ==")
    print(db.run(con, q).to_string(index=False), "\n")

print("== rows_per_day (first 3, last 3) ==")
d = db.run(con, "rows_per_day")
print(pd.concat([d.head(3), d.tail(3)]).to_string(index=False), "\n")

rows = patterns.parse_patterns(pat_path)
by_type = patterns.summarise(rows)
n_laund = int(db.run(con, "label_counts").query("is_laundering == 1")["n_rows"].iloc[0])
print("== patterns file ==")
print(f"transaction lines in patterns: {len(rows):,}  vs is_laundering=1 rows: {n_laund:,}")
print(dict(by_type))
