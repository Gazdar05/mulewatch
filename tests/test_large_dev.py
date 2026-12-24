"""HI-Large development (src/mulewatch/large_dev.py): reading in pieces, which model scores which day, hubs, and ranges."""

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from mulewatch import compare, large_dev, metrics, rolling

FIRST = "2022-08-08"
WEEKS = [["2022-08-29", "2022-09-04"], ["2022-09-05", "2022-09-11"]]


def test_a_tree_from_pieces_is_the_same_tree():
    """14 days do not fit in memory at once. Reading day by day must not change the model at all."""
    rng = np.random.default_rng(0)
    parts = [rng.normal(size=(n, 5)) * [1, 1e6, 0.001, 1, 1] for n in (90_000, 1, 130_000, 60_000)]  # more rows than LightGBM's 200,000 sample
    for p in parts:
        p[rng.random(p.shape) < 0.1] = np.nan
        p[:, 3] = np.round(np.nan_to_num(p[:, 3]))
    whole = np.concatenate(parts)
    y = (np.nan_to_num(whole[:, 0]) + rng.normal(size=len(whole)) > 2).astype(int)
    loads = []

    def load(i):
        loads.append(i)
        return parts[i]

    params = {"objective": "binary", "seed": 1, "deterministic": True, "force_row_wise": True, "num_threads": 2, "verbose": -1, "min_data_in_leaf": 5}
    # built before training, as in hi_medium_trees.fit: LightGBM would otherwise mix the training seed into the choice of
    # its 200,000 sample rows for a table, but not for pieces
    a, b = (lgb.train(params, lgb.Dataset(x, label=y, params={"min_data_in_leaf": 5}).construct(), 20)
            for x in (whole, large_dev.pieces([len(p) for p in parts], load)))
    assert a.model_to_string() == b.model_to_string()
    assert len(loads) <= 2 * len(parts)  # once for the sample, once for the rows: never one load per row


def test_every_question_is_answered_by_a_model_whose_labels_had_arrived():
    days = [d for w in WEEKS for d in large_dev.span(*w)]
    plan = large_dev.models_needed(days, ("never", "weekly", "daily"), (0, 1, 3, 7))
    for how in rolling.WAYS:
        for delay in (0, 1, 3, 7):
            for scored in days:
                end = large_dev.learned_until(scored, days, how, delay)
                assert scored in plan[end]
                assert pd.Timestamp(end) + pd.Timedelta(days=delay + 1) <= pd.Timestamp(scored)
    assert len(plan) == 21 and min(plan) == "2022-08-21" and max(plan) == "2022-09-10"
    assert all(d > end for end, ds in plan.items() for d in ds)


def test_hubs_come_from_days_already_seen():
    busy = pd.DataFrame({"node_id": [1, 1, 2, 3], "day": pd.to_datetime(["2022-08-09", "2022-08-20", "2022-08-20", "2022-08-10"]), "n": [201, 900, 5000, 200]})
    assert large_dev.hubs_until(busy, "2022-08-19") == {1}  # 200 is not more than 200, and account 2 was not busy yet
    assert large_dev.hubs_until(busy, "2022-08-20") == {1, 2}


def made_up(seed=0, days=3, n=4000):
    rng, frames = np.random.default_rng(seed), []
    for k in range(days):
        y = (rng.random(n) < 0.05).astype(int)
        t = pd.DataFrame({"node_id": np.arange(n), "day": pd.Timestamp("2022-08-29") + pd.Timedelta(days=k), "label": y, "ring": np.where(y == 1, np.arange(n) // 40, 10_000 + np.arange(n))})
        good, bad = y * 2 + rng.normal(size=n), y * 1.0 + rng.normal(size=n)
        frames.append((t, [t[["node_id", "day"]].assign(score=good + rng.normal(size=n) * 0.1) for _ in range(2)], [t[["node_id", "day"]].assign(score=bad)]))
    return frames


def test_the_difference_day_by_day_equals_the_one_in_memory():
    frames = made_up()
    truth = pd.concat([f[0] for f in frames], ignore_index=True)
    a = [pd.concat([f[1][s] for f in frames]) for s in range(2)]
    b = [pd.concat([f[2][0] for f in frames])]
    old = compare.daily_difference(truth, a, b, draws=300)
    seen = large_dev.ranges({"a": lambda i: frames[i][1], "b": lambda i: frames[i][2]}, lambda i: frames[i][0], 3, draws=300)
    new = large_dev.difference(seen, "a", "b")
    assert np.allclose(old["difference"], new["difference"], atol=1e-12) and list(old["day"]) == list(new["day"])
    width = lambda t: (t["high"] - t["low"]).to_numpy()
    assert np.allclose(width(new), width(old), rtol=0.35)  # other draws, the same kind of range
    one = large_dev.level(seen, "a")
    want = np.mean([metrics.pr_auc(frames[0][0]["label"], f["score"]) for f in frames[0][1]])
    assert abs(one.set_index("day").loc["2022-08-29", "pr_auc"] - want) < 1e-12


def test_a_recipe_against_itself_has_no_range_at_all():
    """Both sides must get the same draw. With separate draws this would be a wide range around 0."""
    frames = made_up()
    seen = large_dev.ranges({"a": lambda i: frames[i][1], "b": lambda i: frames[i][1]}, lambda i: frames[i][0], 3, draws=50)
    d = large_dev.difference(seen, "a", "b")
    assert (d[["difference", "low", "high"]].to_numpy() == 0).all()


def test_the_simplest_choice_within_the_noise_wins():
    table = {"never": 0.500, "weekly": 0.504, "daily": 0.5049}
    assert large_dev.simplest(table, 0.005) == "never"
    assert large_dev.simplest(table | {"daily": 0.506}, 0.005) == "weekly"
    assert large_dev.simplest(table | {"daily": 0.520}, 0.005) == "daily"
    with pytest.raises(ValueError):
        large_dev.simplest({"never": 0.5, "weekly": float("nan")}, 0.005)


def test_shuffled_line_of_the_recipe():
    rng = np.random.default_rng(0)
    guess = 0.002 + rng.normal(size=20) * 1e-4
    assert large_dev.shuffled_line(real=0.5, shuffled=guess + 1e-5, untrained=guess)["passed"]
    assert not large_dev.shuffled_line(real=0.5, shuffled=guess + 1e-3, untrained=guess)["passed"]
    assert not large_dev.shuffled_line(real=0.0018, shuffled=guess, untrained=guess)["passed"]  # the real model must beat every one
    with pytest.raises(ValueError, match="20"):
        large_dev.shuffled_line(0.5, guess[:5], guess)
