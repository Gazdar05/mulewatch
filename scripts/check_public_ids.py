"""No real account id in any tracked (public) file (Day 19, CDLA-Sharing-1.0 follow-up).

With the local database: every tracked text file is searched for every real account id (all are
9 characters, upper-case hex). Without it (CI): every 9-character upper-case hex word that has a
letter is reported, which catches most ids but not the all-digit ones.
Reads files, git and the database only. Exit 0 only when nothing is found.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "mulewatch.duckdb"
TOKEN = re.compile(r"(?<![0-9A-Za-z_])[0-9A-F]{9}(?![0-9A-Za-z_])")
TEXT_SUFFIXES = {".py", ".sql", ".md", ".csv", ".json", ".ipynb", ".js", ".html", ".toml", ".yml", ".txt", ""}


def found_ids(text: str, ids: set[str]) -> set[str]:
    return {t for t in TOKEN.findall(text) if t in ids}


def hex_like(text: str) -> set[str]:
    return {t for t in TOKEN.findall(text) if re.search(r"[A-F]", t)}


def tracked_text_files() -> list[Path]:
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [ROOT / f for f in out.splitlines() if Path(f).suffix.lower() in TEXT_SUFFIXES and (ROOT / f).is_file()]


def real_ids(con) -> set[str]:
    rows = con.execute("SELECT from_account FROM transactions UNION SELECT to_account FROM transactions").fetchall()
    return {r[0] for r in rows}


def problems(ids: set[str] | None) -> list[str]:
    """ids=None: the shape check only."""
    found = []
    for path in tracked_text_files():
        text = path.read_text(encoding="utf-8", errors="replace")
        hits = found_ids(text, ids) if ids is not None else hex_like(text)
        found += [f"{path.relative_to(ROOT).as_posix()}: {h}" for h in sorted(hits)]
    return found


def main() -> int:
    ids = None
    if DB.exists():
        import duckdb

        ids = real_ids(duckdb.connect(str(DB), read_only=True))
    found = problems(ids)
    for p in found:
        print("FOUND:", p)
    print(f"{'exact' if ids is not None else 'shape'} check: " + ("PASS" if not found else f"FAIL ({len(found)})"))
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
