"""End-of-day gate: the frozen things are still frozen (Day 13b).

Checks, against the block's starting commit (default 85ffe03, Day 13 pushed and green):
- docs/test_unlock_log.md has 0 unlock entries (lines starting with "- ");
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
          "models/tree_day9.txt", "docs/test_unlock_log.md")


def unlock_entries(text: str) -> int:
    return len(re.findall(r"^- ", text, flags=re.M))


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
    n = unlock_entries((ROOT / "docs" / "test_unlock_log.md").read_text(encoding="utf-8"))
    if n:
        found.append(f"test_unlock_log.md has {n} unlock entries (must be 0 before Day 18)")
    if sha256(ROOT / "models" / "tree_day9.txt") != TREE_V1_SHA:
        found.append("tree v1 sha256 changed")
    got = splits.verify(out_dir=ROOT / "data" / "splits", manifest_path=ROOT / "docs" / "split_manifest.json")
    if got["account_days"][:16] != SPLIT_CHECKSUM:
        found.append(f"split checksum {got['account_days'][:16]} != {SPLIT_CHECKSUM}")
    found += [f"frozen file changed since {base}: {p}" for p in changed_since(base)]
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
