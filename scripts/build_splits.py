"""Build the Day 4 split from data/mulewatch.duckdb: Parquet files in data/splits/ and the
manifest docs/split_manifest.json (committed). Rebuilds the Day 3 labels first so it is repeatable.

Run:  .venv/Scripts/python scripts/build_splits.py
Prints the checks that must match the counts measured in Day 4 Stage A (counts only).
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mulewatch import db, labels, splits  # noqa: E402

PATTERNS = ROOT / "data" / "raw" / "HI-Small_Patterns.txt"
EXPECTED = {  # part: transfers, laundering, active, positive, positive accounts, hub days, hub positive days
    "train": (3_248_921, 2_530, 1_534_411, 4_003, 3_471, 90, 69),
    "validation": (965_524, 1_036, 450_244, 1_629, 1_497, 30, 27),
    "test": (862_792, 956, 494_707, 1_499, 1_397, 30, 21),
    "stress": (1_108, 655, 923, 922, 715, 0, 0),
}
COLS = ["transfers", "laundering_transfers", "active_account_days", "positive_account_days",
        "positive_accounts", "hub_account_days", "hub_positive_days"]


def main() -> int:
    con = db.connect(ROOT / "data" / "mulewatch.duckdb")
    labels.build_labels(con, PATTERNS)
    splits.build_splits(con, PATTERNS)
    splits.save_splits(con, ROOT / "data" / "splits")
    m = splits.write_manifest(con, ROOT / "docs" / "split_manifest.json")
    splits.verify(ROOT / "data" / "splits", ROOT / "docs" / "split_manifest.json")
    s = splits.summary(con).set_index("part")
    ok = True
    for part, want in EXPECTED.items():
        got = tuple(int(s.loc[part, c]) for c in COLS)
        good = got == want
        ok &= good
        print(("OK " if good else "BAD"), part, s.loc[part, "first_day"], "to", s.loc[part, "last_day"], got,
              "" if good else f"expected {want}")
    print("continuing positives: validation", int(s.loc["validation", "continuing_positive_account_days"]),
          "test", int(s.loc["test", "continuing_positive_account_days"]))
    print("checksums:", {k: v[:16] for k, v in m["fingerprint"].items()})
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
