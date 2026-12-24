"""The guards of scripts/hi_large_test.py and one whole opening on made-up scores. No real data, no real opening log."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hi_large_gnn as lg  # noqa: E402
import hi_large_test as script  # noqa: E402
from test_hi_large_dev_script import world  # noqa: E402,F401
from mulewatch import sealed  # noqa: E402

YES = "yes, open test A"
SMALL = ("2022-09-26", "2022-09-28")


@pytest.fixture
def place(tmp_path, monkeypatch):
    log = tmp_path / "log.md"
    monkeypatch.setattr(script, "PLAN", replace(sealed.HI_LARGE, test=SMALL, opening_log=str(log), result=str(tmp_path / "results" / "hi_large_test_runs.csv")))
    monkeypatch.setattr(script.dev, "OUT", tmp_path / "data")
    monkeypatch.setattr(script.dev, "RES", tmp_path / "results")
    monkeypatch.setattr(script.hl, "git", lambda *a: "abc1234" if a[0] == "rev-parse" else "")
    return log


def test_the_rehearsal_touches_no_sealed_day():
    assert script.REHEARSAL.days("test") == script.dev.CONFIRM and script.REHEARSAL.test_end <= sealed.HI_LARGE.sealed_from
    assert not set(script.REHEARSAL.days("test")) & set(script.REHEARSAL.days("learn"))
    assert script.PLAN.test_end <= pd.Timestamp("2022-10-24")  # nor does the opening reach test B


def test_the_last_models_learn_until_sep_18_and_score_nothing(world):  # noqa: F811
    assert lg.until_of("final") == "2022-09-18" == script.FINAL_UNTIL and lg.WEEKS["final"] == []
    assert script.dev.window("2022-09-18", 6)[0] == "2022-09-13"
    assert (pd.Timestamp(sealed.HI_LARGE.test[0]) - pd.Timestamp("2022-09-18")).days == 8  # 7 full days in between
    script.dev.fit_and_score("2022-08-28", 6, (0,), [])
    assert (script.dev.MODELS / "partner-L6-2022-08-28-s0.txt").exists() and not list(script.dev.OUT.glob("scores_*"))


def test_an_opening_needs_words_is_logged_first_and_happens_once(place, monkeypatch):
    tables = {k: pd.DataFrame({"pr_auc": [0.5]}) for k in ("runs", "seeds", "cases", "ranges", "differences")} | {"headline": {"headline": "control"}}
    monkeypatch.setattr(script, "run", lambda p, f: tables if place.exists() else pytest.fail("scored before the log line"))
    for words, again in (("", None), ("yes", None), (YES, "a crash that never was")):
        with pytest.raises(SystemExit):
            script.open_test({}, words, again)
    assert not place.exists()
    assert script.open_test({}, YES, None) == 0
    before = place.read_text(encoding="utf-8")
    assert before.count("\n- ") == 1 and YES in before and "abc1234" in before
    for again in (None, "I want better numbers"):
        with pytest.raises(SystemExit, match="no second opening"):
            script.open_test({}, YES, again)
    assert place.read_text(encoding="utf-8") == before


def test_after_a_crash_only_the_same_code_runs_again(place, monkeypatch):
    monkeypatch.setattr(script, "run", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        script.open_test({}, YES, None)
    with pytest.raises(SystemExit, match="already logged"):
        script.open_test({}, YES, None)
    monkeypatch.setattr(script.hl, "git", lambda *a: "src/mulewatch/metrics.py" if a[0] == "diff" else "def5678")
    with pytest.raises(SystemExit, match="code changed"):
        script.open_test({}, YES, "power cut")


def test_a_whole_opening_on_made_up_scores_reaches_the_saved_tables(place, monkeypatch, capsys):
    rng, days, n = np.random.default_rng(0), script.PLAN.days("test"), 600
    skill = {"partner-L6": 1.0, "partner-L14": 2.0, "gnn-L14": 3.0}

    def build(p, hubs):
        for d in days:
            y = (np.arange(n) % 10 == 0).astype(int)
            t = pd.DataFrame({"node_id": np.arange(n), "day": pd.Timestamp(d), "label": y, "listed": (y == 1) & (np.arange(n) % 20 == 0)})
            script.dev.save(t.assign(is_hub=False, under_way=t["listed"] & (t["node_id"] % 40 == 0), ring=np.arange(n) // 3), p.out / f"tagged_{d}.parquet")
        return pd.DataFrame({"day": pd.to_datetime(days), "from_node": [0] * 3, "to_node": [20] * 3, "attempt_id": [1] * 3, "started": pd.to_datetime(days)})

    def score(p, frozen):
        for d in days:
            t = script.load(p, "tagged", d)
            for name, k in skill.items():
                for s in "012":
                    script.keep(p, name, s, d, t[["node_id", "day"]].assign(score=k * t["label"] + rng.normal(size=n)))

    monkeypatch.setattr(script, "build", build)
    monkeypatch.setattr(script, "score", score)
    monkeypatch.setattr(script.hg, "gpu", lambda: None)
    monkeypatch.setattr(script.dev, "busy", lambda: pd.DataFrame({"node_id": [], "day": pd.to_datetime([]), "n": []}))
    monkeypatch.setattr(script.db, "connect", lambda *a, _real=script.db.connect, **k: _real(":memory:"))
    monkeypatch.setattr(script, "window_edges", lambda p, con, d: pd.DataFrame({"src": [0], "dst": [20], "t": [script.graph.day_index(pd.Timestamp(d)) * 1440]}))
    recipes = script.recipes_of(14)
    assert recipes == {"control": ["partner-L6"], "average": ["partner-L14", "gnn-L14"]}
    frozen = {"learned_until": "2022-09-18", "recipes": recipes, "order": list(recipes), "f1_cutoffs": {"control": 1.0, "average": 1.0}, "parts": dict.fromkeys(skill)}
    assert script.open_test(frozen, YES, None) == 0
    res = place.parent / "results"
    runs, seeds = pd.read_csv(res / "hi_large_test_runs.csv"), pd.read_csv(res / "hi_large_test_seeds.csv")
    assert len(runs) == 2 * 3 and len(seeds) == 3 * 3 * 3 and len(pd.read_csv(res / "hi_large_test_cases.csv")) == 3
    assert (runs["positives"] == runs["positives_running"] + runs["positives_named_new"] + runs["positives_no_pattern"]).all()
    assert '"headline": "average"' in (res / "hi_large_test_headline.json").read_text() and "average minus control" in capsys.readouterr().out
    with pytest.raises(sealed.Sealed, match="closed for good"):
        script.load(script.Place(script.PLAN, script.dev.OUT / "test", res), "tagged", days[0])


def test_the_results_file_that_closes_the_days_is_written_last(tmp_path, monkeypatch):
    order = []
    monkeypatch.setattr(pd.DataFrame, "to_csv", lambda self, path, **k: order.append(path.name))
    tables = {k: pd.DataFrame({"a": [1]}) for k in ("runs", "seeds", "cases", "ranges", "differences")} | {"headline": {}}
    script.save(script.Place(script.PLAN, tmp_path, tmp_path), tables)
    assert order[-1] == "hi_large_test_runs.csv" and len(order) == 5


def test_every_day_is_built_on_its_own_connection_that_is_closed_again(place, tmp_path, monkeypatch):
    """The first rehearsal ran out of memory on its sixth day: one connection for all days never gave its memory back."""
    opened, built = [], []

    class Con:
        closed = False

        def close(self):
            self.closed = True

    def connect(*a, **k):
        assert all(c.closed for c in opened), "two connections at once"
        opened.append(Con())
        return opened[-1]

    monkeypatch.setattr(script.db, "connect", connect)
    monkeypatch.setattr(script.sealed, "tune", lambda *a, **k: None)
    monkeypatch.setattr(script.opening, "unseal", lambda con, *a: setattr(con, "unsealed", True) or 5)
    monkeypatch.setattr(script.sealed, "build_day", lambda con, day, plan, out: built.append((day, con, con.unsealed)))
    monkeypatch.setattr(script.rings, "laundering_links", lambda con, *a, **k: con.unsealed and "links")
    monkeypatch.setattr(script, "tag", lambda *a: None)
    (tmp_path / "truth_2022-09-27.parquet").touch()  # finished before a crash: not built again
    assert script.build(script.Place(script.PLAN, tmp_path, tmp_path), set()) == "links"
    assert [d for d, *_ in built] == ["2022-09-26", "2022-09-28"]
    assert len({id(c) for _, c, _ in built}) == 2 and all(u for *_, u in built) and all(c.closed for c in opened)
