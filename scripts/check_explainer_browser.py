"""Open the explainer in headless Chrome and check that it really draws (end-of-day gate, Day 13b).

The Python tests read the page's files but never run its JavaScript, so a JavaScript error can blank
every demo while all tests pass (it happened on Day 13). This script loads docs/explainer/index.html in
headless Chrome, takes the page after its scripts ran, and fails if:
- a demo box (id="demo-...") listed in the source page is missing or empty after the scripts ran;
- a fact (data-f="...") is empty, "n/a" or "undefined".
Chrome is already installed on this machine (no install). Exit 0 only when nothing is wrong.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "explainer" / "index.html"
CHROME_PATHS = (r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
BAD_FACT = {"", "n/a", "undefined", "null", "nan"}
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}


def demo_ids(source_html: str) -> set[str]:
    """The demo boxes the source page declares."""
    return set(re.findall(r'id="(demo-[\w-]+)"', source_html))


class _Walker(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []  # (tag, demo_id or None, fact_key or None)
        self.demo_content = {}  # demo id -> number of child tags plus non-blank text pieces
        self.fact_text = {}  # fact key -> text
        self.sections = 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        for _, demo, _ in self.stack:
            if demo:
                self.demo_content[demo] += 1
        if tag == "section":
            self.sections += 1
        demo = a.get("id") if (a.get("id") or "").startswith("demo-") else None
        if demo:
            self.demo_content.setdefault(demo, 0)
        fact = a.get("data-f")
        if fact is not None:
            self.fact_text.setdefault(fact, "")
        if tag not in VOID:
            self.stack.append((tag, demo, fact))

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in VOID and self.stack:
            self.stack.pop()

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                break

    def handle_data(self, data):
        if not data.strip():
            return
        for _, demo, fact in self.stack:
            if demo:
                self.demo_content[demo] += 1
            if fact is not None:
                self.fact_text[fact] += data


def inspect(dom_html: str, expected_demos=None) -> dict:
    """Problems in a rendered page (the DOM after the scripts ran)."""
    w = _Walker()
    w.feed(dom_html)
    problems = [f"demo box {d} is empty" for d, n in sorted(w.demo_content.items()) if n == 0]
    problems += [f"demo box {d} is missing" for d in sorted(set(expected_demos or ()) - set(w.demo_content))]
    problems += [f"fact {k} shows {t.strip()!r}" for k, t in sorted(w.fact_text.items()) if t.strip().lower() in BAD_FACT]
    return {"problems": problems, "demos": len(w.demo_content), "facts": len(w.fact_text), "sections": w.sections}


def chrome() -> str:
    for p in (os.environ.get("CHROME_PATH"), *CHROME_PATHS):
        if p and Path(p).exists():
            return p
    raise SystemExit("Chrome or Edge not found; set CHROME_PATH")


def render(page: Path = PAGE) -> str:
    with tempfile.TemporaryDirectory() as profile:  # a throwaway profile: no saved answers, no history
        out = subprocess.run([chrome(), "--headless=new", "--disable-gpu", f"--user-data-dir={profile}",
                              "--virtual-time-budget=8000", "--dump-dom", page.resolve().as_uri()],
                             capture_output=True, text=True, encoding="utf-8", timeout=120)
    if out.returncode != 0 or "<html" not in out.stdout.lower():
        raise SystemExit(f"Chrome failed: {out.stderr[-500:]}")
    return out.stdout


def main() -> int:
    got = inspect(render(), expected_demos=demo_ids(PAGE.read_text(encoding="utf-8")))
    for p in got["problems"]:
        print("PROBLEM:", p)
    print(f"{got['sections']} sections, {got['demos']} demo boxes, {got['facts']} facts checked")
    print("EXPLAINER DRAWS: PASS" if not got["problems"] else "EXPLAINER DRAWS: FAIL")
    return 0 if not got["problems"] else 1


if __name__ == "__main__":
    sys.exit(main())
