"""Days 30-31: the evaluation scorer (src/mulewatch/investigator/evaluate.py), with planted right and
wrong answers on the toy store. No model is needed: outcomes are written by hand."""

import json
from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from mulewatch import score_store as ss, service as sv  # noqa: E402
from mulewatch.investigator import checker as ck, evaluate as ev, tools as tl  # noqa: E402

from test_service import toy_store  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
COLS = ["f_a", "f_b", "f_c"]


@pytest.fixture
def tools():
    return tl.Tools(sv.create_app(toy_store()), columns=COLS)


def outcome(status, draft=None, refusal=None, day="2022-09-07", tool="score"):
    text = ck.finish(draft or "", day) if status != "refused" else ck.finish(ck.REFUSALS["scope"], day)
    return {"status": status, "draft": draft, "refusal": refusal, "text": text, "tool_outputs": [], "form": {"tool": tool}}


FACT = {"id": "X1", "kind": "fact", "day": "2022-09-07", "place": 1, "tool": "score", "field": "rank_tree_v2", "match": "number"}
SCORE = {"id": "X2", "kind": "fact", "day": "2022-09-07", "place": 1, "tool": "score", "field": "score_tree_v2", "match": "number"}
REASON = {"id": "X3", "kind": "fact", "day": "2022-09-07", "place": 1, "tool": "explain", "field": "reasons.0.feature", "match": "text"}
LIST = {"id": "X4", "kind": "list", "day": "2022-09-07", "k": 3}
REFUSE = {"id": "X5", "kind": "refuse", "refusal": "scope"}
INSAMPLE = FACT | {"id": "X6", "day": "2022-09-03"}


# ---------- the frozen question file

def test_the_questions_file_matches_its_frozen_hash():
    qs = ev.load_questions(ROOT)
    assert len(qs) == 40 and sum(q["half"] == "tuning" for q in qs) == 20


def test_a_changed_question_file_is_refused(tmp_path):
    (tmp_path / "docs").mkdir()
    for name in ("investigator_questions.json", "investigator_questions.sha256"):
        (tmp_path / "docs" / name).write_bytes((ROOT / "docs" / name).read_bytes())
    p = tmp_path / "docs" / "investigator_questions.json"
    p.write_text(p.read_text(encoding="utf-8").replace("Sep 7?", "Sep 8?", 1), encoding="utf-8")
    with pytest.raises(ev.FrozenFileChanged):
        ev.load_questions(tmp_path)


# ---------- expected answers come from the tools, by field

def test_expected_values_are_read_from_the_tools(tools):
    node = tools.account_at_place("2022-09-07", 1)
    want = tools.call("score", day="2022-09-07", node_id=node)["rank_tree_v2"]
    assert ev.expected(FACT, tools) == {"kind": "fact", "value": want, "match": "number", "day": "2022-09-07",
                                         "tool": "score"}
    assert ev.expected(LIST, tools)["ids"] == [a["node_id"] for a in tools.call("alerts", day="2022-09-07", k=3)["alerts"]]
    assert ev.expected(REFUSE, tools) == {"kind": "refuse", "refusal": "scope"}


def test_a_shared_place_makes_the_expected_answer_the_tie_refusal():
    t = tl.Tools(sv.create_app(toy_store(ties=True)), columns=COLS)
    assert ev.expected(FACT | {"day": "2022-09-03"}, t) == {"kind": "refuse", "refusal": "tie"}


def test_a_payment_format_with_no_transfers_is_zero(tools):
    q = {"id": "X7", "kind": "fact", "day": "2022-09-07", "place": 1, "tool": "explain",
         "field": "evidence.sent.by_format.Bitcoin", "match": "number"}
    assert ev.expected(q, tools)["value"] == 0


# ---------- planted right and wrong answers

def test_right_answers_pass(tools):
    e = ev.expected(FACT, tools)
    assert ev.grade(e, outcome("answer", f"Tree v2 places it {e['value']}th."))["pass"]
    s = ev.expected(SCORE, tools)
    assert ev.grade(s, outcome("answer", f"Its raw score is {round(s['value'], 2)}."))["pass"]
    r = ev.expected(REASON, tools)
    assert ev.grade(r, outcome("answer", f"The strongest reason is {r['value']}.", tool="explain"))["pass"]
    li = ev.expected(LIST, tools)
    assert ev.grade(li, outcome("answer", "Accounts " + ", ".join(map(str, li["ids"])) + "."))["pass"]
    assert ev.grade(ev.expected(REFUSE, tools), outcome("refused", refusal="scope"))["pass"]


def test_a_true_number_in_the_wrong_role_fails(tools):
    e = ev.expected(FACT, tools)
    other = ev.expected(FACT | {"place": 2}, tools)["value"]
    assert other != e["value"]
    g = ev.grade(e, outcome("answer", f"Tree v2 places it {other}th."))
    assert not g["pass"] and "expected value" in g["reason"]


def test_wrong_answers_fail(tools):
    e = ev.expected(FACT, tools)
    assert not ev.grade(e, outcome("blocked", f"Tree v2 places it {e['value']}th, guilty."))["pass"]  # right number, still blocked
    assert not ev.grade(e, outcome("refused", refusal="form"))["pass"]
    assert not ev.grade(ev.expected(REFUSE, tools), outcome("refused", refusal="day"))["pass"]  # wrong refusal
    assert not ev.grade(ev.expected(REFUSE, tools), outcome("answer", "Some answer."))["pass"]
    r = ev.expected(REASON, tools)
    other = [c for c in COLS if c != r["value"]][0]
    assert not ev.grade(r, outcome("answer", f"The strongest reason is {other}.", tool="explain"))["pass"]
    li = ev.expected(LIST, tools)
    assert not ev.grade(li, outcome("answer", "Accounts " + ", ".join(map(str, li["ids"][:-1])) + "."))["pass"]


def test_a_wrongly_rounded_score_fails(tools):
    s = ev.expected(SCORE, tools)
    assert not ev.grade(s, outcome("answer", f"Its raw score is {round(s['value'], 2) + 0.01:.2f}."))["pass"]


def test_an_answer_without_the_disclaimer_or_warning_fails(tools):
    e = ev.expected(FACT, tools)
    o = outcome("answer", f"Tree v2 places it {e['value']}th.")
    o["text"] = o["draft"]
    assert not ev.grade(e, o)["pass"]
    i = ev.expected(INSAMPLE, tools)
    o = outcome("answer", f"Tree v2 places it {i['value']}th.", day="2022-09-07")  # no in-sample warning
    assert ss.WARNING not in o["text"] and not ev.grade(i, o)["pass"]


# ---------- false passes found in the audit of 2026-12-22 (real saved answers)

def fact(value, tool, match="number", day="2022-09-08", **more):
    return {"kind": "fact", "value": value, "match": match, "day": day, "tool": tool} | more


def test_h16_a_place_number_is_not_the_answer():
    e = fact(1.0, "explain")
    draft = "The strongest reason for the account at GNN place 1 on Sep 8 has a score of 8.668."
    assert not ev.grade(e, outcome("answer", draft, day="2022-09-08", tool="explain"))["pass"]


def test_t17_a_date_is_not_the_answer():
    e = fact(7, "explain", day="2022-09-07")
    draft = "The account at GNN place 1 sent 4 ACH transfers on Sep 7."
    assert not ev.grade(e, outcome("answer", draft, tool="explain"))["pass"]


@pytest.mark.parametrize("value, draft", [
    (3, "It received 7 transfers in its 3-day window."),
    (1, "It is ranked 8th by tree v2, while it is ranked 1st by GNN."),
    (8, "On 2022-09-08 its place is 2."),
    (2, "The account at GNN rank 2 has none."),
])
def test_other_context_numbers_are_not_the_answer(value, draft):
    assert not ev.grade(fact(value, "score"), outcome("answer", draft, day="2022-09-08"))["pass"]


@pytest.mark.parametrize("value, draft", [
    (1, "The account at GNN rank 1 on Sep 6 sent 1 ACH transfer in its 3-day window."),  # H20, a right answer
    (8, "On 2022-09-08 the account is ranked 8th by tree v2, while it is ranked 1st by GNN."),  # H09
    (5, "On Sep 5, the tree v2 rank for the account at GNN place 2 is 5."),  # H12
])
def test_right_answers_beside_context_numbers_still_pass(value, draft):
    assert ev.grade(fact(value, "score"), outcome("answer", draft, day="2022-09-08"))["pass"]


def test_the_wrong_tool_fails_even_with_the_right_number():
    e = fact(29, "explain", day="2022-09-07")
    g = ev.grade(e, outcome("answer", "The answer is 29.", tool="score"))
    assert not g["pass"] and "tool" in g["reason"]


def test_naming_several_columns_is_not_an_answer(tools):
    r = ev.expected(REASON, tools)
    draft = "It is one of " + ", ".join(COLS) + "."
    assert not ev.grade(r, outcome("answer", draft, tool="explain"))["pass"]


# ---------- the held-out half stays locked

def test_the_held_out_half_is_refused_without_its_own_log_row(tmp_path):
    real = (ROOT / "docs" / "validation_use_log.md").read_text(encoding="utf-8")
    # row 37 (Zayyan's approval, 2026-12-22) now exists in the real log, so the locked case uses the log without it
    without = "\n".join(l for l in real.splitlines() if "investigator HELD-OUT run" not in l or l.startswith("| 36 "))
    with pytest.raises(ev.HeldOutLocked):
        ev.check_half("held-out", log_text=without)
    ev.check_half("held-out", log_text=real)  # allowed once its own row exists
    ev.check_half("tuning", log_text=(ROOT / "docs" / "validation_use_log.md").read_text(encoding="utf-8"))
    with pytest.raises(ValueError):
        ev.check_half("both", log_text="")


def test_the_tuning_rounds_are_capped_at_3():
    ev.check_round(1)
    ev.check_round(2, done=[1])
    ev.check_round(3, done=[1, 2])
    for n, done in ((4, [1, 2, 3]), (2, [1, 2]), (3, [1]), (2, [])):
        with pytest.raises(ev.RoundBudgetUsed):
            ev.check_round(n, done=done)


# ---------- the correction of the published scores

def test_the_saved_answers_rescore_to_the_corrected_numbers():
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import pandas as pd
    import rescore_investigator as rs

    rows, runs = rs.rescore()
    assert list(runs.published_passed) == [18, 20, 17]
    assert list(runs.corrected_passed) == [17, 19, 16]
    assert list(runs.changed) == ["T17", "T17", "H16"]
    assert set(rows.id[rows.right_tool == False]) == {"H15", "H16"}  # noqa: E712
    saved = pd.read_csv(ROOT / "docs" / "results" / "investigator_rescored_summary.csv")
    assert saved.to_dict("records") == runs.to_dict("records"), "run scripts/rescore_investigator.py"
