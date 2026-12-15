"""Day 2: print the exploration queries on the already-loaded HI-Small table.

Usage: python -I scripts/explore_hi_small.py [db_path] [Patterns.txt]
Needs the table from scripts/validate_hi_small.py.
"""

import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mulewatch import db, patterns  # noqa: E402

pd.set_option("display.width", 220, "display.max_columns", 50, "display.max_rows", 100)

db_path = sys.argv[1] if len(sys.argv) > 1 else db.DEFAULT_DB_PATH
con = db.connect(db_path, read_only=True)

QUERIES = [  # (query file, parameters)
    ("explore_amount_by_currency", {}), ("explore_amount_by_label", {"fmt": "ALL"}),
    ("explore_amount_by_label", {"fmt": "ACH"}), ("explore_format_by_label", {}),
    ("explore_currency_by_label", {}), ("explore_ach_rate_by_currency", {}),
    ("explore_format_vs_selftransfer", {}), ("explore_bitcoin_crosstab", {}),
    ("explore_fx_ratio", {}), ("explore_fx_spread", {}), ("explore_movement_by_label", {}),
    ("explore_banks", {}), ("explore_bank_concentration", {}), ("explore_bank_id_padding", {}),
    ("explore_txn_per_account", {}), ("explore_top_senders", {}),
    ("explore_bank_senders", {"bank": "070"}), ("explore_account_roles", {}),
    ("explore_account_multi_bank", {}), ("explore_accounts_touching_laundering", {}),
    ("explore_hour_of_day", {}), ("explore_midnight_spike", {}),
    ("explore_midnight_by_format", {}), ("explore_hour0_by_day", {}),
    ("explore_day1_hourly", {}), ("explore_format_by_day", {}),
]
for q, kw in QUERIES:
    print(f"== {q} {kw or ''} ==")
    print(db.run(con, q, **kw).to_string(index=False), "\n")

if len(sys.argv) > 2:
    # Direction check: in fan-out blocks one account should send to many; in fan-in the reverse.
    stats = defaultdict(list)
    blocks = patterns.parse_blocks(sys.argv[2])
    for typ, rows in blocks:
        stats[typ].append(patterns.distinct_endpoints(rows))
    print("== pattern blocks: (distinct senders, distinct receivers) per block ==")
    for typ, v in sorted(stats.items()):
        s = pd.DataFrame(v, columns=["senders", "receivers"])
        print(f"{typ:15s} blocks={len(s):3d}  senders min/max={s.senders.min()}/{s.senders.max()}"
              f"  receivers min/max={s.receivers.min()}/{s.receivers.max()}")

    tagged = patterns.tag_laundering(db.run(con, "laundering_rows"), patterns.to_frame(blocks))
    print("\n== laundering rows by typology (missing = in no listed attempt) ==")
    print(tagged.groupby(["typology", "payment_format"], dropna=False).size().to_string())
