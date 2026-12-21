"""End-of-day gate: the frozen things are still frozen (Day 13b).

Checks, against the block's starting commit (default 85ffe03, Day 13 pushed and green):
- docs/test_unlock_log.md holds exactly the one approved Day 18 opening (a test line, then a stress line,
  with the reason Zayyan approved on 2026-12-21) and has not changed since the opening commit 6b03372.
  Before Day 18 this check required 0 entries; scripts/compare_models.py still refuses to open anything
  while the log has any entry, so the test days cannot be opened a second time;
- tree v1 (models/tree_day9.txt) still has its frozen sha256;
- the split files still match docs/split_manifest.json (splits.verify) with checksum 671f1102e600301f;
- no committed change since the base commit to the split, feature and graph manifests, tree v1's plan
  and manifest, the neighbour budget, or the model file.
Reads files and git only. Exit 0 only when nothing changed.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TREE_V1_SHA = "389df7b19d875445fcf591473e04d7fa99475da90f83b72a2905f2ae3c7cf943"
SPLIT_CHECKSUM = "671f1102e600301f"
FROZEN = ("docs/split_manifest.json", "docs/feature_manifest.json", "docs/graph_manifest.json",
          "docs/model_manifest.json", "docs/model_plan.json", "docs/gnn_neighbour_budget.json",
          "models/tree_day9.txt")
OPENED_AT = "6b03372"  # the commit that recorded the one Day 18 opening
FROZEN_SINCE_OPENING = ("docs/test_unlock_log.md",)
APPROVED_REASON = "Day 18: one opening for GNN, tree v1 and tree v2, approved by Zayyan on 2026-12-21"


def unlock_entries(text: str) -> int:
    return len(re.findall(r"^- ", text, flags=re.M))


def unlock_log_problems(text: str) -> list[str]:
    """Exactly two entries: test, then stress, both with the approved reason."""
    entries = [line for line in text.splitlines() if line.startswith("- ")]
    got = [tuple(line.split(" | ")[1:3]) if line.count(" | ") >= 3 else ("?", line) for line in entries]
    want = [("test", APPROVED_REASON), ("stress", APPROVED_REASON)]
    if got != want:
        return [f"test_unlock_log.md must hold exactly the approved Day 18 test and stress lines; found {got}"]
    return []


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def changed_since(base: str, paths=FROZEN) -> list[str]:
    out = subprocess.run(["git", "diff", "--name-only", base, "--", *paths], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout
    dirty = subprocess.run(["git", "status", "--porcelain", "--", *paths], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout
    return sorted(set(out.split()) | {line[3:] for line in dirty.splitlines()})


def problems(base: str) -> list[str]:
    from mulewatch import splits

    found = []
    found += unlock_log_problems((ROOT / "docs" / "test_unlock_log.md").read_text(encoding="utf-8"))
    if sha256(ROOT / "models" / "tree_day9.txt") != TREE_V1_SHA:
        found.append("tree v1 sha256 changed")
    got = splits.verify(out_dir=ROOT / "data" / "splits", manifest_path=ROOT / "docs" / "split_manifest.json")
    if got["account_days"][:16] != SPLIT_CHECKSUM:
        found.append(f"split checksum {got['account_days'][:16]} != {SPLIT_CHECKSUM}")
    found += [f"frozen file changed since {base}: {p}" for p in changed_since(base)]
    found += [f"changed since the opening {OPENED_AT}: {p}" for p in changed_since(OPENED_AT, FROZEN_SINCE_OPENING)]
    return found


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="85ffe03")
    args = parser.parse_args()
    found = problems(args.base)
    for p in found:
        print("PROBLEM:", p)
    print("PROTECTED FILES: PASS" if not found else "PROTECTED FILES: FAIL")
    return 0 if not found else 1


if __name__ == "__main__":
    sys.exit(main())
