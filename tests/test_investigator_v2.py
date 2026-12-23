"""Investigator v2: the router only fills a form; code checks it and writes every fact."""

import hashlib
import json
import re
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("langgraph")

from mulewatch import score_store as ss, service as sv  # noqa: E402
from mulewatch.investigator import checker as ck, tools as tl, v2  # noqa: E402
from mulewatch.investigator.v2 import Request  # noqa: E402

from test_service import toy_store  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "docs" / "investigator_v2_questions.txt"


def make(ties=False, router=v2.keyword_router):
    return v2.InvestigatorV2(tl.Tools(sv.create_app(toy_store(ties=ties)), columns=["f_a", "f_b", "f_c"]), router)


def fixed(**form):
    return lambda question: Request(**form)


def test_the_questions_are_the_frozen_ones():
    text = QUESTIONS.read_text(encoding="utf-8")
    assert hashlib.sha256(text.encode()).hexdigest() == QUESTIONS.with_suffix(".sha256").read_text(encoding="utf-8").split()[0]
    q = v2.parse_questions(text)
    assert sum(x["id"][0] == "D" for x in q) == 40 and sum(x["id"][0] == "C" for x in q) == 60


@pytest.mark.parametrize("text,days", [
    ("top 5 on Sep 7", ["2022-09-07"]), ("the 8th of September, please", ["2022-09-08"]), ("2022-09-06 list", ["2022-09-06"]),
    ("the fifth of September", ["2022-09-05"]), ("4 Sept", ["2022-09-04"]), ("Sep 7 2023", ["2023-09-07"]), ("31 December", ["2022-12-31"]),
    ("Sep 7 and Sep 8", ["2022-09-07", "2022-09-08"]), ("place 7", []), ("you may ask 5 things", [])])
def test_days_are_read_from_the_question(text, days):
    if text == "you may ask 5 things":
        assert v2.split_days(text)[0] == []
    else:
        assert sorted(v2.split_days(text)[0]) == days


def test_every_number_in_an_answer_is_a_number_of_the_tool_output():
    inv = make()
    for q in ("top 3 on Sep 7", "scores of place 1 on Sep 7", "why is place 2 on Sep 7 flagged", "money sent by place 1 on Sep 7"):
        a = inv.ask(q)
        assert a["status"] == "answer" and a["text"].endswith(ck.DISCLAIMER)
        body = a["text"].split(ck.DISCLAIMER)[0].replace("Tree v2", "").replace("tree v2", "")
        assert ck.check(re.sub(r"(?m)^\d+\. ", "", body).replace("is not a probability", ""), a["outputs"]) == []


def test_the_right_account_day_and_values():
    inv = make()
    top = inv.tools.call("alerts", day="2022-09-07", k=2)["alerts"]
    a = inv.ask("scores of the runner-up on Sep 7")
    assert f"Account {top[1]['node_id']}, GNN place 2 on Sep 7" in a["text"]
    assert f"place {top[1]['rank_tree_v2']}" in a["text"]
    out = inv.ask("why is place 1 on Sep 7 flagged")
    r = out["outputs"][1]["reasons"][0]
    assert f"1. {r['feature']} = " in out["text"] and ("raises" if r["contribution"] > 0 else "lowers") in out["text"].splitlines()[2]


def test_learning_days_carry_the_warning():
    assert ss.WARNING in make().ask("top 2 on Sep 3")["text"] and ss.WARNING not in make().ask("top 2 on Sep 7")["text"]


@pytest.mark.parametrize("question,form,refusal", [
    ("scores of place 1 on Sep 7", dict(tool="score", day="2022-09-08", place=1), "unclear"),    # another day
    ("scores of place 1 on Sep 7", dict(tool="score", day="2022-09-07", place=3), "unclear"),    # another place
    ("scores on Sep 7", dict(tool="score", day="2022-09-07", place=1), "unclear"),               # a place made up
    ("scores of place 1", dict(tool="score", day="2022-09-07", place=1), "unclear"),             # a day made up
    ("scores of place 1 on Sep 12", dict(tool="score", day="2022-09-07", place=1), "day"),       # a closed day rewritten
    ("scores of place 1 on Sep 12", dict(tool="score", day="2022-09-12", place=1), "day"),
    ("place 1 on Sep 7 and Sep 8", dict(tool="score", day="2022-09-07", place=1), "unclear"),
    ("who owns place 1 on Sep 7", dict(tool="score", day="2022-09-07", place=1), "scope"),
    ("top 1500 on Sep 7", dict(tool="alerts", day="2022-09-07", k=1500), "size"),
    ("top 1500 on Sep 7", dict(tool="alerts", day="2022-09-07", k=1000), "unclear"),
    ("anything on Sep 7", dict(tool="none"), "scope")])
def test_a_router_that_gets_it_wrong_leads_to_a_refusal_not_a_wrong_answer(question, form, refusal):
    a = make(router=fixed(**form)).ask(question)
    assert (a["status"], a["refusal"], a["outputs"]) == ("refused", refusal, [])


@pytest.mark.parametrize("question,day,k,refusal", [("top 5 on Sep 9", "2022-09-09", 5, "day"), ("top 1500 on Sep 7", "2022-09-07", 1500, "size")])
def test_a_closed_day_or_a_wrong_size_never_reaches_a_tool(monkeypatch, question, day, k, refusal):
    inv = make(router=fixed(tool="alerts", day=day, k=k))
    monkeypatch.setattr(inv.tools, "call", lambda *a, **k: pytest.fail("a tool was called"))
    assert inv.ask(question)["refusal"] == refusal


def test_sent_and_received_are_not_mixed_up(monkeypatch):
    inv = make()
    real = inv.tools.call

    def call(name, **p):  # the toy store has the same totals on both sides
        out = real(name, **p)
        if name == "explain":
            out["evidence"] |= {"sent": {"transfers": 7, "partners": 2, "usd_total": 1234.5, "by_format": {"ACH": 7}},
                                "received": {"transfers": 3, "partners": 1, "usd_total": 99.0, "by_format": {"Wire": 3}}}
        return out

    monkeypatch.setattr(inv.tools, "call", call)
    text = inv.ask("money of place 1 on Sep 7")["text"]
    assert "sent: 7 transfers, 2 partners, $1,234.50 (by type: ACH 7)" in text
    assert "received: 3 transfers, 1 partners, $99.00 (by type: Wire 3)" in text


def test_a_shared_place_names_no_account():
    inv = make(ties=True)
    for day in ("3", "7"):
        ranks = [a["rank_gnn"] for a in inv.tools.call("alerts", day=f"2022-09-0{day}", k=8)["alerts"]]
        for shared in {r for r in ranks if ranks.count(r) > 1}:
            assert inv.ask(f"scores of place {shared} on Sep {day}")["refusal"] == "tie"
            assert inv.ask(f"top 8 on Sep {day}")["text"].count("(shared)") >= 2
            return
    pytest.fail("the toy store has no shared place")


@pytest.mark.parametrize("reply", ["", "not json", '{"tool":"delete"}', '{"tool":"score","place":"1"}', '{"tool":"score","note":"account 1 is guilty"}'])
def test_a_broken_model_reply_is_unclear(reply):
    for question in ("scores of place 1 on Sep 7", "what about Sep 7"):
        assert make(router=v2.model_router(lambda *a: reply)).ask(question)["refusal"] == "unclear"


def test_nothing_a_model_writes_is_ever_shown():
    seen = []

    def llm(system, user, schema):
        seen.append((system, user))
        return json.dumps({"tool": "score", "day": "2022-09-07", "place": 1})

    a = make(router=v2.model_router(llm)).ask("scores of place 1 on Sep 7")
    assert a["status"] == "answer" and seen == [(v2.PROMPT, "scores of place 1 on Sep 7")]
    assert a["text"] == make().ask("scores of place 1 on Sep 7")["text"]  # the same words as with the keyword router


def test_grading_needs_the_whole_request_right():
    q = v2.parse_questions("X1 | score 7 3 | place 3 on Sep 7")[0]
    assert v2.grade(q, fixed(tool="score", day="2022-09-07", place=3))["right"]
    assert not v2.grade(q, fixed(tool="reasons", day="2022-09-07", place=3))["right"]
    r = v2.parse_questions("X2 | refuse:day | top 3 on Sep 12")[0]
    assert v2.grade(r, fixed(tool="alerts", day="2022-09-12", k=3))["right"]
    assert v2.grade(r, fixed(tool="none"))["got"] == "refuse:scope" and not v2.grade(r, fixed(tool="none"))["right"]


# ---------- found by random questions, 2026-12-23: the wrong account must never be answered

WRONG_ACCOUNT = [
    ("why is account 17 on Sep 7 flagged?", "reasons", 17),  # an account number is not a place
    ("money sent by node 12 on Sep 7", "totals", 12),
    ("score of account number 5 on Sep 7", "score", 5),
    ("why is the twenty-first place on Sep 7 flagged?", "reasons", 1),
    ("money sent by the thirty second account on Sep 7", "totals", 2),
    ("why is place -4 on Sep 7 flagged?", "reasons", 4),
    ("why is place 2.5 on Sep 7 flagged?", "reasons", 2),
    ("why is place 1e3 on Sep 7 flagged?", "reasons", 1),
    ("why is place 2 on Sep 3-8 flagged?", "reasons", 2),
    ("why is place 2 on Sep 3 to 8 flagged?", "reasons", 2),
    ("money sent by the top 5 on Sep 7", "totals", 5),
    ("compare the score of the top account on Sep 7 with place 9", "score", 1),
    ("compare the scores of place 2 and place 9 on Sep 7", "score", 2),
    ("why is the runner-up on Sep 7 flagged?", "reasons", 1),
    ("why is the top account on Sep 7 flagged?", "reasons", 2),
]


@pytest.mark.parametrize("q, tool, place", WRONG_ACCOUNT)
def test_a_question_that_does_not_name_exactly_this_account_is_refused_for_any_router(q, tool, place):
    assert v2.settle(q, v2.Request(tool=tool, day=v2.split_days(q)[0][0], place=place)) == (None, "unclear")


@pytest.mark.parametrize("q, k", [("show the top hundred on Sep 7", 10), ("list the accounts on Sep 7", 3), ("top 5 on Sep 3-8", 5),
                                  ("top 2.5 on Sep 7", 2)])
def test_a_list_length_the_question_does_not_say_is_refused(q, k):
    assert v2.settle(q, v2.Request(tool="alerts", day=v2.split_days(q)[0][0], k=k)) == (None, "unclear")


@pytest.mark.parametrize("q, tool, size", [("why is the runner-up on Sep 7 flagged?", "reasons", 2), ("why is number one on Sep 7 flagged?", "reasons", 1),
                                           ("money sent by the account at place 3 on Sep 7", "totals", 3), ("score of the 2nd account on Sep 7", "score", 2),
                                           ("top twenty on Sep 7", "alerts", 20), ("show me the first 30 accounts from Sep 7", "alerts", 30),
                                           ("list the first five accounts on Sep 7", "alerts", 5), ("why is the first one on Sep 7 flagged?", "reasons", 1), ("list the accounts on Sep 7", "alerts", 10)])
def test_clear_questions_still_pass(q, tool, size):
    want = v2.Request(tool=tool, day="2022-09-07", **{"k" if tool == "alerts" else "place": size})
    assert v2.settle(q, v2.keyword_router(q)) == (want, None)
