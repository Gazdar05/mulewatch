"""No real account id in any tracked (public) file (Day 19, CDLA-Sharing-1.0 follow-up).

With the local databases (HI-Small, HI-Medium and HI-Large): every id-shaped word in a tracked text file is looked up
among the real account ids (all are 9 characters, upper-case hex). Without them (CI): every 9-character upper-case hex word that has a
letter is reported, which catches most ids but not the all-digit ones.
Reads files, git and the database only. Exit 0 only when nothing is found.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATABASES = tuple(ROOT / "data" / f"{name}.duckdb" for name in ("mulewatch", "hi_medium", "hi_large"))
TOKEN = re.compile(r"(?<![0-9A-Za-z_])[0-9A-F]{9}(?![0-9A-Za-z_])")
TEXT_SUFFIXES = {".py", ".sql", ".md", ".csv", ".json", ".ipynb", ".js", ".html", ".toml", ".yml", ".txt", ""}


def found_ids(text: str, ids: set[str]) -> set[str]:
    return {t for t in TOKEN.findall(text) if t in ids}


def hex_like(text: str) -> set[str]:
    return {t for t in TOKEN.findall(text) if re.search(r"[A-F]", t)}


def tracked_text_files() -> list[Path]:
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [ROOT / f for f in out.splitlines() if Path(f).suffix.lower() in TEXT_SUFFIXES and (ROOT / f).is_file()]


def real_among(words: set[str], databases) -> set[str]:
    """The words that are an account id in one of the datasets."""
    import duckdb

    found = set()
    for path in databases if words else ():
        con = duckdb.connect(str(path), read_only=True)
        found |= {r[0] for r in con.execute("SELECT DISTINCT account FROM accounts WHERE account IN (SELECT unnest(?))", [sorted(words)]).fetchall()}
        con.close()
    return found


def problems(databases) -> list[str]:
    """databases=None: the shape check only."""
    texts = {p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf-8", errors="replace") for p in tracked_text_files()}
    if databases is None:
        return [f"{name}: {h}" for name, text in texts.items() for h in sorted(hex_like(text))]
    ids = real_among({w for text in texts.values() for w in TOKEN.findall(text)}, databases)
    return [f"{name}: {h}" for name, text in texts.items() for h in sorted(found_ids(text, ids))]


def main() -> int:
    here = [d for d in DATABASES if d.exists()]
    found = problems(here or None)
    for p in found:
        print("FOUND:", p)
    for d in DATABASES:
        if here and d not in here:
            print(f"NOTE: not checked against {d.name}, which is not on this computer")
    print((f"exact check ({', '.join(d.name for d in here)}): " if here else "shape check: ") + ("PASS" if not found else f"FAIL ({len(found)})"))
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
