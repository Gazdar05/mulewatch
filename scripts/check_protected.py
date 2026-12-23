"""End-of-day gate: the frozen things are still frozen (Day 13b).

Checks, against the block's starting commit (default 85ffe03, Day 13 pushed and green):
- docs/test_unlock_log.md holds exactly the one approved Day 18 opening (a test line, then a stress line,
  with the reason Zayyan approved on 2026-12-21) and has not changed since the opening commit 6b03372.
  Before Day 18 this check required 0 entries; scripts/compare_models.py still refuses to open anything
  while the log has any entry, so the test days cannot be opened a second time;
- tree v1 (models/tree_day9.txt) still has its frozen sha256;
- the split files still match docs/split_manifest.json (splits.verify) with checksum 671f1102e600301f;
- no committed change since the base commit to the split, feature and graph manifests, tree v1's plan
  and manifest, the neighbour budget, or the model file;
- release 1 is history: no result table and no manifest of the tag release-1 was changed or removed;
- release 2: the recipe equals its tag. The HI-Medium test days (Sep 12-16) were opened on 2026-12-24 with Zayyan's approval;
  the opening log, the frozen settings and the results have not changed since the commit that recorded them;
- release 3: nothing of HI-Large from Sep 19 on exists.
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

HI_MEDIUM_OPENED = True  # 2026-12-24, twice logged: the first run died before any score was shown
HI_MEDIUM_OPENED_AT = "610842f"  # the commit that holds the opening log and the results exactly as the run wrote them
FROZEN_SINCE_HI_MEDIUM = ("docs/hi_medium_opening_log.md", "docs/hi_medium_frozen.json", "docs/results/hi_medium_test_runs.csv",
                          "docs/results/hi_medium_test_ranges.csv", "docs/results/hi_medium_test_differences.csv", "docs/results/hi_medium_test_headline.json")
HI_LARGE_SEALED_FROM = "2022-09-19"
HI_MEDIUM_DAYS = tuple(f"2022-09-{d}" for d in range(12, 17))


def hi_large_problems(root: Path) -> list[str]:
    """Any trace of HI-Large from Sep 19 on (docs/hi_large_recipe.md): built days, scores, a test result or an opening log."""
    found = [root / "docs" / "hi_large_opening_log.md", *(root / "docs" / "results").glob("hi_large_test_*")]
    for f in (root / "data" / "hi_large").rglob("*"):
        days = re.findall(r"2022-\d\d-\d\d", f.name)
        found += [f] if any(d >= HI_LARGE_SEALED_FROM for d in days) else []
    return [f"HI-Large is sealed from {HI_LARGE_SEALED_FROM}, but this exists: {f.relative_to(root).as_posix()}" for f in found if f.exists()]


def hi_medium_problems(root: Path, opened: bool = HI_MEDIUM_OPENED) -> list[str]:
    """Any trace of the sealed days: an opening log, a test result, or a file of such a day."""
    if opened:
        return []
    found = [root / "docs" / "hi_medium_opening_log.md", *(root / "docs" / "results").glob("hi_medium_test_*")]
    found += [f for d in HI_MEDIUM_DAYS for f in (root / "data" / "hi_medium").rglob(f"*{d}*")]
    return [f"the HI-Medium test days are sealed, but this exists: {f.relative_to(root).as_posix()}" for f in found if f.exists()]


def changed_history(name_status: str) -> list[str]:
    """Release 1 result tables and manifests that were changed, renamed or removed. New files are fine."""
    lines = [line.split("\t") for line in name_status.splitlines() if line]
    return [f[1] for f in lines if not f[0].startswith("A") and re.fullmatch(r"docs/(results/.+|[^/]+\.json)", f[1])]


def tag_diff(tag: str, *paths: str) -> str:
    return subprocess.run(["git", "diff", "--name-status", tag, "--", *paths], cwd=ROOT, capture_output=True, text=True, check=True).stdout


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
    found += [f"release 1 history changed: {p}" for p in changed_history(tag_diff("release-1", "docs"))]
    found += ["the recipe differs from the tag hi-medium-recipe"] if tag_diff("hi-medium-recipe", "docs/hi_medium_recipe.md") else []
    found += hi_medium_problems(ROOT)
    found += [f"changed since the HI-Medium opening {HI_MEDIUM_OPENED_AT}: {p}" for p in changed_since(HI_MEDIUM_OPENED_AT, FROZEN_SINCE_HI_MEDIUM)]
    found += hi_large_problems(ROOT)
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
