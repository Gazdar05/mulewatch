"""The explainer browser check (scripts/check_explainer_browser.py): its DOM inspection, on made-up pages.

The real check needs Chrome and runs in the end-of-day gate; these tests check the rules it applies.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_explainer_browser as cb  # noqa: E402

GOOD = """<main><section id="s1"><h2>1.</h2><b data-f="a.b" class="fact">1,629</b>
<div id="demo-one"><svg><rect></rect></svg></div><div id="demo-two"><button>x</button></div></section>
<section id="s2"><div id="demo-road" data-x="1"><div class="road"><button>Day 13</button></div></div></section></main>"""


def test_a_good_page_passes():
    got = cb.inspect(GOOD, expected_demos={"demo-one", "demo-two", "demo-road"})
    assert got["problems"] == [] and got["demos"] == 3 and got["facts"] == 1 and got["sections"] == 2


def test_an_empty_demo_is_caught():
    page = GOOD.replace('<div id="demo-two"><button>x</button></div>', '<div id="demo-two"></div>')
    assert any("demo-two" in p for p in cb.inspect(page)["problems"])


def test_an_empty_or_missing_fact_is_caught():
    for bad in ('<b data-f="a.b"></b>', '<b data-f="a.b" class="fact">n/a</b>', '<b data-f="a.b" class="fact">undefined</b>'):
        page = GOOD.replace('<b data-f="a.b" class="fact">1,629</b>', bad)
        assert any("a.b" in p for p in cb.inspect(page)["problems"]), bad


def test_a_demo_missing_from_the_page_is_caught():
    got = cb.inspect(GOOD, expected_demos={"demo-one", "demo-two", "demo-road", "demo-new"})
    assert any("demo-new" in p for p in got["problems"])


def test_expected_demos_come_from_the_source_page():
    src = (Path(__file__).resolve().parents[1] / "docs" / "explainer" / "index.html").read_text(encoding="utf-8")
    demos = cb.demo_ids(src)
    assert "demo-sampling" in demos and "demo-road" in demos and len(demos) >= 20
