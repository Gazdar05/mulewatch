"""The guards of scripts/hi_medium_test.py. No real data, and the real opening log is never touched."""

import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hi_medium_test as script  # noqa: E402

YES = "yes, open the test days"
TABLES = {k: pd.DataFrame({"pr_auc": [0.5]}) for k in ("runs", "ranges", "differences")} | {"headline": {"headline": "tree"}}


@pytest.fixture
def place(tmp_path, monkeypatch):
    log = tmp_path / "log.md"
    monkeypatch.setattr(script.hm, "PLAN", replace(script.hm.PLAN, opening_log=str(log), result=str(tmp_path / "results" / "hi_medium_test_runs.csv")))
    monkeypatch.setattr(script.hm, "RES", tmp_path / "results")
    monkeypatch.setattr(script.hm, "DATA", tmp_path / "data")
    monkeypatch.setattr(script, "git", lambda *a: "abc1234" if a[0] == "rev-parse" else "")
    monkeypatch.setattr(script, "run", lambda place, frozen: (None, None, TABLES) if log.exists() else pytest.fail("scored before the log line"))
    return log


def test_an_opening_needs_words_and_is_logged_before_anything_is_scored(place):
    with pytest.raises(SystemExit):
        script.open_test_days({}, "", None)
    assert not place.exists()
    assert script.open_test_days({}, YES, None) == 0
    lines = [s for s in place.read_text(encoding="utf-8").splitlines() if s.startswith("- ")]
    assert len(lines) == 1 and YES in lines[0] and "abc1234" in lines[0]


def test_there_is_no_second_opening(place):
    script.open_test_days({}, YES, None)
    before = place.read_text(encoding="utf-8")
    for again in (None, "I want better numbers"):
        with pytest.raises(SystemExit, match="no second opening"):
            script.open_test_days({}, YES, again)
    assert place.read_text(encoding="utf-8") == before


def test_after_a_crash_only_the_same_code_runs_again_and_that_is_logged(place, monkeypatch):
    monkeypatch.setattr(script, "run", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        script.open_test_days({}, YES, None)
    with pytest.raises(SystemExit, match="already logged"):
        script.open_test_days({}, YES, None)
    monkeypatch.setattr(script, "git", lambda *a: "src/mulewatch/metrics.py" if a[0] == "diff" else "def5678")
    with pytest.raises(SystemExit, match="code changed"):
        script.open_test_days({}, YES, "power cut")
    monkeypatch.setattr(script, "git", lambda *a: "" if a[0] == "diff" else "abc1234")
    monkeypatch.setattr(script, "run", lambda *a: (None, None, TABLES))
    assert script.open_test_days({}, YES, "power cut") == 0
    assert place.read_text(encoding="utf-8").count("\n- ") == 2 and "again, power cut" in place.read_text(encoding="utf-8")


def test_again_without_a_first_run_is_refused(place):
    with pytest.raises(SystemExit, match="already logged"):
        script.open_test_days({}, YES, "crash")
    assert not place.exists()


def test_the_rehearsal_plan_contains_no_test_day():
    assert not set(script.REHEARSAL.days("test")) & set(script.sealed.HI_MEDIUM.days("test"))
    assert script.REHEARSAL.end <= pd.Timestamp(script.sealed.HI_MEDIUM.test[0])
    assert script.REHEARSAL.opening_log == ""


def test_the_long_runs_keep_the_computer_awake_and_check_does_not(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(script, "stay_awake", lambda: calls.append("awake"))
    monkeypatch.setattr(script, "problems", lambda frozen: [])
    monkeypatch.setattr(script, "FROZEN", tmp_path / "f.json")
    (tmp_path / "f.json").write_text("{}")
    monkeypatch.setattr(script, "rehearse", lambda f: calls.append("rehearse") or 0)
    monkeypatch.setattr(script, "open_test_days", lambda f, w, a: calls.append("open") or 0)
    for what in ("check", "rehearse", "open"):
        monkeypatch.setattr(sys, "argv", ["x", what])
        assert script.main() == 0
    assert calls == ["awake", "rehearse", "awake", "open"]


def test_a_whole_opening_on_made_up_scores_reaches_the_saved_tables(tmp_path, monkeypatch, capsys):
    """Everything after the models have scored: saving, reading back, the tables, the log. The first rehearsal crashed here."""
    import numpy as np

    rng, log = np.random.default_rng(0), tmp_path / "log.md"
    monkeypatch.setattr(script.hm, "PLAN", replace(script.hm.PLAN, opening_log=str(log), result=str(tmp_path / "results" / "hi_medium_test_runs.csv")))
    monkeypatch.setattr(script.hm, "RES", tmp_path / "results")
    monkeypatch.setattr(script.hm, "DATA", tmp_path / "data")
    monkeypatch.setattr(script, "git", lambda *a: "abc1234" if a[0] == "rev-parse" else "")
    days, n = script.hm.PLAN.days("test"), 400
    truth = pd.concat([pd.DataFrame({"node_id": range(n), "day": pd.Timestamp(d), "label": (np.arange(n) % 10 == 0).astype(int)}) for d in days], ignore_index=True)
    truth = truth.assign(is_hub=False, under_way=truth["label"] == 1, listed=truth["label"] == 1, ring=[f"r{i % 40}" for i in range(len(truth))])
    skill = {"tree": 1.0, "partner": 2.0, "gnn": 2.0}

    def score(recipes):
        def fill(place, frozen):
            for r in recipes:
                for s in "012":
                    for d in days:
                        t = truth[truth["day"] == d]
                        script.keep(place, r, s, d, t[["node_id", "day"]].assign(score=skill[r] * t["label"] + rng.normal(size=n)))
        return fill

    monkeypatch.setattr(script, "build", lambda place: truth)
    monkeypatch.setattr(script, "score_trees", score(("tree", "partner")))
    monkeypatch.setattr(script, "score_gnn", score(("gnn",)))
    frozen = {"recipes": {r: {"length": 1, "seeds": {s: {"f1_cutoff": 1.0} for s in "012"}} for r in skill}}
    assert script.open_test_days(frozen, YES, None) == 0
    runs = pd.read_csv(tmp_path / "results" / "hi_medium_test_runs.csv")
    assert len(runs) == 3 * 3 * 5 and set(runs["day"]) == set(days)
    assert runs.groupby("recipe")["pr_auc"].mean()["tree"] < runs.groupby("recipe")["pr_auc"].mean()["partner"]
    import results_tables

    assert all("Sep 16" in t for t in results_tables.tables("test", tmp_path / "results") if "Sep 12" in t)
    assert "headline" in capsys.readouterr().out


def test_the_rehearsal_compares_every_account_of_the_day_exactly():
    days = ["2022-09-09", "2022-09-10"]
    frame = pd.concat([pd.DataFrame({"node_id": range(5), "day": pd.Timestamp(d), "score": [0.1, 0.2, 0.3, 0.4, 0.5]}) for d in days], ignore_index=True)
    saved = frame[frame["day"] == days[1]].copy()
    assert script.score_gap(frame, saved, days[1]) == 0.0
    changed = saved.assign(score=saved["score"] + [0, 0, 0, 0, 1e-12])
    assert 0 < script.score_gap(frame, changed, days[1]) < 1e-11
    for wrong in (saved.iloc[:-1], saved.assign(node_id=saved["node_id"] + 1), saved.assign(score=float("nan"))):
        assert script.score_gap(frame, wrong, days[1]) == float("inf")
    assert script.score_gap(frame, saved.iloc[:0], "2022-09-11") == float("inf")  # nothing compared is not "the same"
