import pandas as pd
import pytest

from mulewatch import setup_days


def runs(**by_length):
    return pd.DataFrame([(int(k[1:]), s, d, v + 0.01 * s) for k, v in by_length.items() for s in (0, 1) for d in ("a", "b")],
                        columns=["length", "seed", "day", "pr_auc"])


def test_the_shortest_length_within_the_noise_wins():
    assert setup_days.choose_length(runs(n150=0.400, n300=0.446, n600=0.450)) == 300
    assert setup_days.choose_length(runs(n150=0.400, n300=0.440, n600=0.450)) == 600


def test_uneven_runs_are_refused():
    with pytest.raises(ValueError):
        setup_days.choose_length(runs(n150=0.4, n300=0.4).iloc[1:])
    with pytest.raises(ValueError):
        setup_days.choose_length(pd.concat([runs(n150=0.4)] * 2))


def test_the_cut_off_is_the_best_f1_over_all_days_together():
    t = pd.DataFrame({"node_id": [1, 2, 3, 1, 2, 3], "day": ["a"] * 3 + ["b"] * 3, "label": [1, 0, 0, 1, 1, 0]})
    s = t[["node_id", "day"]].assign(score=[9.0, 1, 2, 5, 4, 3])
    assert setup_days.f1_cutoff(t, s) == (1.0, 4.0)
