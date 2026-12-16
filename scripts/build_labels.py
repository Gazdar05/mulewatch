"""Build the Day 3 labels from data/mulewatch.duckdb and save them as Parquet in data/labels/.

Run:  .venv/Scripts/python scripts/build_labels.py
Prints the checks that must match the numbers measured on Day 3 (Stage A).
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mulewatch import db, labels  # noqa: E402

PATTERNS = ROOT / "data" / "raw" / "HI-Small_Patterns.txt"
EXPECTED = {  # measured on Day 3, all 18 days (see docs/label_definition.md)
    "accounts": 515_088, "hub accounts": 15,
    "transaction rows": 5_078_345, "laundering rows": 5_177, "unlisted laundering rows": 1_968,
    "account-days": 2_480_285, "positive account-days": 8_053, "distinct positive accounts": 6_357,
}


def main() -> int:
    con = db.connect(ROOT / "data" / "mulewatch.duckdb")
    labels.build_labels(con, PATTERNS)
    paths = labels.save_labels(con, ROOT / "data" / "labels")
    one = lambda q: int(con.execute(q).fetchone()[0])  # noqa: E731
    got = {
        "accounts": one("SELECT count(*) FROM accounts"),
        "hub accounts": one("SELECT count(*) FROM accounts WHERE is_hub"),
        "transaction rows": one("SELECT count(*) FROM transaction_labels"),
        "laundering rows": one("SELECT sum(label) FROM transaction_labels"),
        "unlisted laundering rows": one("SELECT count(*) FROM transaction_labels WHERE typology = 'UNLISTED'"),
        "account-days": one("SELECT count(*) FROM account_day_labels"),
        "positive account-days": one("SELECT sum(label) FROM account_day_labels"),
        "distinct positive accounts": one("SELECT count(DISTINCT node_id) FROM account_day_labels WHERE label = 1"),
    }
    ok = True
    for k, want in EXPECTED.items():
        flag = "OK " if got[k] == want else "BAD"
        ok &= got[k] == want
        print(f"{flag} {k}: {got[k]:,} (expected {want:,})")
    print("saved:", *[str(p.relative_to(ROOT)) for p in paths], sep="\n  ")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
