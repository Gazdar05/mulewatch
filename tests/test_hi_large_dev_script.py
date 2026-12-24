"""scripts/hi_large_dev.py on a small made-up month: what a model may learn from, and that a stopped run continues."""

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import hi_large_dev as dev  # noqa: E402
from mulewatch import large_dev, sealed, trees  # noqa: E402

N, HUB = 400, 7


@pytest.fixture()
def world(tmp_path, monkeypatch):
    """Aug 8 - Sep 11, N accounts a day, one hub that becomes busy on Aug 25. `usd_out` tells laundering a little."""
    out, res = tmp_path / "data", tmp_path / "res"
    out.mkdir(), res.mkdir()
    rng = np.random.default_rng(0)
    for d in large_dev.span("2022-08-08", "2022-09-11"):
        y = (rng.random(N) < 0.1).astype(int)
        rows = pd.DataFrame(rng.normal(size=(N, len(trees.ALLOWED))), columns=list(trees.ALLOWED)).assign(node_id=np.arange(N), day=pd.Timestamp(d))
        rows["usd_out"] += 1.5 * y
        truth = pd.DataFrame({"node_id": np.arange(N), "day": pd.Timestamp(d), "label": y, "listed": y == 1})
        dev.save(rows, out / f"rows_{d}.parquet")
        dev.save(truth, out / f"truth_{d}.parquet")
        dev.save(truth.assign(is_hub=truth["node_id"] == HUB, under_way=False, ring=np.arange(N)), out / f"tagged_{d}.parquet")
    dev.save(pd.DataFrame({"node_id": [HUB], "day": [pd.Timestamp("2022-08-25")], "n": [500]}), out / "busy.parquet")
    for name, value in (("OUT", out), ("RES", res), ("MODELS", tmp_path / "models"), ("RUNS", res / "runs.csv"), ("CHOICES", res / "choices.json"), ("ROUNDS", 5)):
        monkeypatch.setattr(dev, name, value)
    return tmp_path


def test_a_hub_is_left_out_only_once_it_was_seen_to_be_one(world):
    x, y = dev.learning_rows("2022-08-21", 6)
    assert sum(map(len, x)) == len(y) == 6 * N
    x, y = dev.learning_rows("2022-08-28", 6)
    assert sum(map(len, x)) == len(y) == 6 * (N - 1)


def test_a_model_never_scores_a_day_it_learned_from(world):
    with pytest.raises(trees.NotAllowed):
        dev.fit_and_score("2022-08-29", 6, (0,), ["2022-08-29"])
    with pytest.raises(sealed.Sealed):
        dev.read("truth", "2022-09-19")


def test_empty_labels_stop_the_training(world):
    p = dev.OUT / "truth_2022-08-20.parquet"
    t = dev.read("truth", "2022-08-20")
    dev.save(t.assign(label=np.where(t["node_id"] == 1, np.nan, t["label"])), p)
    with pytest.raises(sealed.Sealed):
        dev.learning_rows("2022-08-21", 6)


def test_unknown_accounts_count_as_normal(world):
    dev.fit_and_score(dev.FULL_UNTIL, 6, (0,), large_dev.span("2022-08-14", "2022-08-28"), measure=False)
    _, full = dev.learning_rows("2022-08-21", 14)
    _, known = dev.learning_rows("2022-08-21", 14, "alerts")
    first = 6 * N  # Aug 8-13: everybody was looked at
    assert (known[:first] == full[:first]).all() and known[first:].sum() < full[first:].sum() and (known <= full).all()
    s = pd.read_parquet(dev.score_path(dev.name_of(dev.FULL_UNTIL, 6), 0, "2022-08-14"))
    top = s.nlargest(2, "score")["node_id"].to_numpy()  # 50 per 10,000 of 400 accounts
    want = np.where(np.isin(np.arange(N), top), full[first:first + N], 0)
    assert (known[first:first + N] == want).all()


def test_all_steps_run_and_a_second_run_changes_nothing(world, capsys):
    dev.lengths()
    dev.retrain()
    dev.alerts()
    runs, choices = dev.runs(), json.loads(dev.CHOICES.read_text())
    assert choices["learning_days"] in (6, 7, 14) and choices["retrain"] in ("never", "weekly", "daily")
    assert not runs.duplicated(["model", "seed", "day"]).any()
    assert (pd.to_datetime(runs["day"]) > pd.to_datetime(runs["learned_until"])).all()
    before = {p.name: p.stat().st_mtime_ns for p in dev.MODELS.iterdir()}
    dev.lengths()
    dev.retrain()
    assert dev.runs().equals(runs) and {p.name: p.stat().st_mtime_ns for p in dev.MODELS.iterdir()} == before
    t = pd.read_csv(dev.RES / "hi_large_retraining.csv")
    assert len(t) == 12 and t["pr_auc"].notna().all()


def test_a_missing_score_is_an_error_not_a_smaller_average(world):
    dev.fit_and_score("2022-08-21", 6, (0,), ["2022-08-29"])
    with pytest.raises(ValueError, match="missing"):
        dev.schedule(6, "never", 7)


def test_the_saved_model_gives_the_saved_scores(world):
    dev.fit_and_score("2022-08-21", 6, (1,), ["2022-08-30"])
    b = lgb.Booster(model_file=str(dev.MODELS / "partner-L6-2022-08-21-s1.txt"))
    r = dev.read("rows", "2022-08-30")
    s = pd.read_parquet(dev.score_path("partner-L6-2022-08-21", 1, "2022-08-30"))
    assert np.array_equal(b.predict(r[dev.COLUMNS].to_numpy("float64"), raw_score=True), s["score"])
