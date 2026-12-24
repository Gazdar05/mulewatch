"""The report and the headline rule of the HI-Large final test (docs/hi_large_recipe.md), on made-up numbers."""

import numpy as np
import pandas as pd
import pytest

from mulewatch import large_opening as lo


def diff(won, low, high, days=21):
    v = np.where(np.arange(days) < won, 0.01, -0.01)
    return pd.DataFrame({"day": [f"d{i}" for i in range(days)] + ["all days"], "difference": [*v, v.mean()], "low": [0.0] * days + [low], "high": [0.0] * days + [high]})


@pytest.mark.parametrize("won, low, high, champion, words", [
    (17, 0.001, 0.02, "average", "clearly beats"), (16, 0.001, 0.02, "control", "no clear difference"),
    (21, -0.001, 0.02, "control", "no clear difference"), (0, -0.02, -0.001, "control", "clearly lower")])
def test_the_next_recipe_takes_the_place_only_if_it_clearly_wins(won, low, high, champion, words):
    out = lo.headline(["control", "average"], {("average", "control"): diff(won, low, high)})
    assert out["headline"] == champion and out["steps"] == [{"recipe": "average", "against": "control", "wording": words}]


def test_a_later_recipe_has_to_beat_the_one_in_place():
    d = {("b", "a"): diff(10, -1, 1), ("c", "a"): diff(21, .1, 1), ("c", "b"): diff(0, -1, -.1)}
    assert lo.headline(["a", "b", "c"], d)["headline"] == "c"  # b never took the place, so c only has to beat a
    d["b", "a"] = diff(21, .1, 1)
    assert lo.headline(["a", "b", "c"], d)["headline"] == "b"
    with pytest.raises(KeyError):
        lo.headline(["a", "b"], {("c", "a"): d["c", "a"]})


def test_three_groups_and_every_positive_is_in_exactly_one():
    rng = np.random.default_rng(1)
    n = 5000
    t = pd.DataFrame({"node_id": np.arange(n), "day": pd.Timestamp("2022-09-26"), "label": (rng.random(n) < .05).astype(int), "is_hub": False})
    t["listed"] = (t["label"] == 1) & (rng.random(n) < .6)
    t["under_way"] = t["listed"] & (rng.random(n) < .7)
    s = t[["node_id", "day"]].assign(score=rng.random(n) + t["label"] * .5)
    m = lo.day_row(t, s, cutoff=0.9)
    assert m["positives"] == m["positives_running"] + m["positives_named_new"] + m["positives_no_pattern"] > 100
    top = s.assign(y=t["label"], new=t["listed"] & ~t["under_way"]).nlargest(m["alerts_50_per_10k"], "score")
    assert m["recall_50_per_10k_named_new"] == pytest.approx(top["new"].sum() / m["positives_named_new"])
    flagged = s["score"] >= 0.9
    assert m["f1"] == pytest.approx(2 * t["label"][flagged].sum() / (flagged.sum() + t["label"].sum()))


def test_the_cut_off_is_chosen_on_all_check_days_together():
    days = [(np.array([1, 0, 0]), np.array([3.0, 2.0, 1.0])), (np.array([1, 1, 0]), np.array([2.5, 0.5, 0.2]))]
    f1, cut = lo.f1_cutoff(days)
    y, s = np.concatenate([d[0] for d in days]), np.concatenate([d[1] for d in days])
    best = max((2 * y[s >= c].sum() / ((s >= c).sum() + y.sum()), c) for c in s)
    assert f1 == pytest.approx(best[0]) and cut in s
