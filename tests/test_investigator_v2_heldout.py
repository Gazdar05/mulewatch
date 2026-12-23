"""The held-out run of investigator v2: frozen questions, honest counting, the rule for choosing. No question is run on a router here."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import investigator_v2_eval as ev  # noqa: E402
import investigator_v2_heldout as ho  # noqa: E402


def test_the_outside_questions_are_frozen_and_say_who_wrote_them():
    qs = ho.frozen(ho.OUTSIDE)
    assert [q["id"] for q in qs] == [f"Z{i:02d}" for i in range(1, 21)] and sum(q["refusal"] is not None for q in qs) == 7
    assert qs[3]["question"] == "wat are the top 5 acounts on setpember 6"  # typos stay
    assert "not by Zayyan" in ho.OUTSIDE.read_text(encoding="utf-8")


def test_a_changed_question_file_is_refused(tmp_path):
    f = tmp_path / "q.txt"
    f.write_text("Z01 | alerts 7 10 | x\n", encoding="utf-8")
    f.with_suffix(".sha256").write_text("0" * 64, encoding="utf-8")
    with pytest.raises(SystemExit, match="changed"):
        ho.frozen(f)


def test_every_kind_of_mistake_is_counted_once():
    row = lambda i, want, got, right: {"router": "keywords", "id": i, "want": want, "got": got, "right": right}
    s = ho.summary(pd.DataFrame([row("Z01", '{"tool":"alerts"}', '{"tool":"alerts"}', True), row("Z02", '{"tool":"score"}', '{"tool":"alerts"}', False),
                                 row("Z03", '{"tool":"score"}', "refuse:unclear", False), row("Z04", "refuse:scope", '{"tool":"score"}', False),
                                 row("Z05", "refuse:scope", "refuse:unclear", False), row("C01", "refuse:day", "refuse:day", True)]))
    z = s[s["group"] == "20 from outside"].iloc[0]
    assert (z["right"], z["of"], z["answered_but_should_refuse"], z["wrong_request"], z["refused_but_should_answer"], z["wrong_reason"]) == (1, 5, 1, 1, 1, 1)
    assert s[s["group"] == "60 by Claude"].iloc[0]["right"] == 1


def test_the_model_is_used_only_if_it_is_better():
    assert ho.choose({"keywords": 60, "model": 60}) == "keywords" and ho.choose({"keywords": 60, "model": 61}) == "model"


def test_a_second_run_is_refused(tmp_path, monkeypatch):
    done = tmp_path / "done.csv"
    done.write_text("x\n", encoding="utf-8")
    monkeypatch.setattr(ev, "FINAL", done)
    monkeypatch.setattr(ho, "CODE", ("README.md",))
    with pytest.raises(SystemExit, match="already used"):
        ho.main("run")
