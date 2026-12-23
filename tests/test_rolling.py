"""Late labels and retraining: which days may a model learn from? (docs/hi_large_recipe.md)"""

import numpy as np
import pandas as pd
import pytest

from mulewatch import rolling

FIRST = "2022-08-08"


def test_without_delay_learning_ends_the_day_before():
    assert rolling.learning_days("2022-08-29", delay=0, length=3, first=FIRST) == ["2022-08-26", "2022-08-27", "2022-08-28"]


def test_a_delay_moves_the_window_and_keeps_its_length():
    for delay in (0, 1, 3, 7):
        d = rolling.learning_days("2022-08-29", delay, 14, FIRST)
        assert len(d) == 14 and pd.Timestamp(d[-1]) == pd.Timestamp("2022-08-28") - pd.Timedelta(days=delay)


def test_too_few_days_is_an_error_not_a_shorter_window():
    with pytest.raises(ValueError, match="2022-08-08"):
        rolling.learning_days("2022-08-29", delay=7, length=15, first=FIRST)


def test_the_final_plan_is_exactly_a_delay_of_seven_days():
    assert rolling.learning_days("2022-09-26", 7, 6, FIRST)[-1] == "2022-09-18"


def test_training_dates():
    days = [str(d.date()) for d in pd.date_range("2022-08-29", "2022-09-11")]
    assert set(rolling.trained_on(days, "never").values()) == {"2022-08-29"}
    weekly = rolling.trained_on(days, "weekly")
    assert sorted(set(weekly.values())) == ["2022-08-29", "2022-09-05"] and weekly["2022-09-04"] == "2022-08-29" and weekly["2022-09-05"] == "2022-09-05"
    assert rolling.trained_on(days, "daily") == {d: d for d in days}
    with pytest.raises(ValueError):
        rolling.trained_on(days, "hourly")


def test_no_schedule_ever_uses_a_label_that_has_not_arrived():
    days = [str(d.date()) for d in pd.date_range("2022-08-29", "2022-09-11")]
    for how in ("never", "weekly", "daily"):
        for delay in (0, 1, 3, 7):
            for scored, trained in rolling.trained_on(days, how).items():
                last = rolling.learning_days(trained, delay, 7, FIRST)[-1]
                assert pd.Timestamp(last) + pd.Timedelta(days=delay + 1) <= pd.Timestamp(scored)


def test_only_alerted_accounts_have_a_label():
    y, on_list = np.array([1, 0, 1, 0]), np.array([True, True, False, False])
    keep, label = rolling.labels_from_alerts(y, on_list)
    assert keep.tolist() == [True, True, True, True] and label.tolist() == [1, 0, 0, 0]  # a missed one is wrongly taken as normal


def test_ring_draws_are_the_same_everywhere_and_look_like_poisson():
    units = np.arange(200_000)
    a, b = rolling.unit_draws(units, draw=3, seed=1), rolling.unit_draws(units[::-1], draw=3, seed=1)[::-1]
    assert (a == b).all() and not (a == rolling.unit_draws(units, draw=4, seed=1)).all()
    assert abs(a.mean() - 1) < 0.01 and abs(a.var() - 1) < 0.02 and abs((a == 0).mean() - np.exp(-1)) < 0.005
    other = rolling.unit_draws(units, draw=4, seed=1)
    assert abs(np.corrcoef(a, other)[0, 1]) < 0.01
