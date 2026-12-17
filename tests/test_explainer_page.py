"""Tests for the explainer page (docs/explainer/index.html, app.js, toy.js).

What they protect: the page text and code hold no result numbers of their own (only toy.js, made-up, may);
every number the page shows names an existing fact in data.js; nothing loads from the internet.
"""

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_explainer as be  # noqa: E402

EXP = ROOT / "docs" / "explainer"


@pytest.fixture(scope="module")
def data():
    return be.build()


# ---------- the page ----------

NUMBER = re.compile(r"\d{1,3}(?:,\d{3})+|\d+\.\d+|\d+\s?%")


def _prose(html: str) -> str:
    html = re.sub(r"<script\b.*?</script>", " ", html, flags=re.S)
    html = re.sub(r"<style\b.*?</style>", " ", html, flags=re.S)
    html = re.sub(r"<(\w+)[^>]*\bdata-toy\b[^>]*>.*?</\1>", " ", html, flags=re.S)
    return re.sub(r"<[^>]+>", " ", html)


def test_prose_check_catches_a_planted_number():
    planted = "<p>The tree reached 0.3929 and found 1,629 mules, 90% of them.</p><p data-toy>toy 0.50</p>"
    assert NUMBER.findall(_prose(planted)) == ["0.3929", "1,629", "90%"]


def test_page_prose_has_no_hard_coded_numbers():
    found = NUMBER.findall(_prose((EXP / "index.html").read_text(encoding="utf-8")))
    assert not found, f"numbers typed into the page text (fill them from data.js): {found}"


def test_page_code_has_no_result_numbers():
    code = (EXP / "app.js").read_text(encoding="utf-8")
    code = re.sub(r"//[^\n]*", "", code)
    assert not re.findall(r"(?<![\w.])\d{4,}(?![\w])", code), "4+ digit number in app.js"
    assert not re.findall(r"\d\.\d{3,}", code), "decimal with 3+ places in app.js"


def test_toy_file_says_made_up():
    head = (EXP / "toy.js").read_text(encoding="utf-8")[:400]
    assert "MADE-UP" in head


def test_every_fact_used_by_the_page_exists(data):
    html = (EXP / "index.html").read_text(encoding="utf-8")
    keys = set(re.findall(r'data-f="([^"]+)"', html))
    assert keys, "the page shows no facts"
    missing = keys - set(data["facts"])
    assert not missing, missing


def test_page_loads_nothing_from_the_internet():
    for name in ["index.html", "app.js", "toy.js"]:
        text = (EXP / name).read_text(encoding="utf-8")
        assert "http://" not in text and "https://" not in text, name
    html = (EXP / "index.html").read_text(encoding="utf-8")
    for src in re.findall(r'<script[^>]+src="([^"]+)"', html):
        assert (EXP / src).exists(), src
