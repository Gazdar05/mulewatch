"""Release 3 ideas 1 and 2: the average of models, and the second look at an account's partners."""

import numpy as np
import pandas as pd
import pytest

from mulewatch import blend

DAY = pd.Timestamp("2022-09-09")
T = 8 * 1440


def s(*values, nodes=None):
    return pd.DataFrame({"node_id": nodes if nodes is not None else range(len(values)), "day": DAY, "score": values})


def e(*rows):
    return pd.DataFrame(rows, columns=["src", "dst", "t"])


def test_average_counts_each_kind_of_model_once_not_each_seed():
    tree, gnn = [s(0.0, 2.0), s(2.0, 4.0), s(1.0, 3.0)], [s(5.0, -1.0)]
    out = blend.average({"tree": tree, "gnn": gnn})
    assert out["score"].tolist() == [3.0, 1.0]  # (1 + 5) / 2 and (3 - 1) / 2


def test_average_refuses_other_accounts_and_does_not_care_about_row_order():
    with pytest.raises(ValueError, match="same accounts"):
        blend.average({"a": [s(1.0, 2.0)], "b": [s(1.0, 2.0, nodes=[0, 7])]})
    a, b = s(1.0, 2.0, 3.0), s(3.0, 0.0, 9.0)
    assert blend.average({"a": [a], "b": [b.iloc[::-1]]}).equals(blend.average({"a": [a], "b": [b]}))


def look(scores, edges, **kw):
    return blend.second_look(scores, edges, weight=0.5, learned_before="2022-09-09", **kw)["score"].tolist()


def test_a_high_partner_raises_an_account_and_a_low_one_never_lowers_it():
    base = s(0.0, 4.0, -6.0, 0.0)  # typical account (the middle score): 0
    assert look(base, e((0, 1, T), (2, 3, T))) == [2.0, 4.0, -6.0, 0.0]


def test_it_works_both_ways_and_counts_a_partner_once():
    base = s(0.0, 4.0, 0.0)
    assert look(base, e((1, 0, T))) == look(base, e((0, 1, T), (0, 1, T + 1), (1, 0, T + 2))) == [2.0, 4.0, 0.0]


def test_hubs_give_nothing_but_can_be_raised():
    base = s(0.0, 4.0, 0.0, 6.0, 0.0)
    assert look(base, e((0, 1, T), (3, 1, T), (4, 3, T)), hubs={1}) == [0.0, 7.0, 0.0, 6.0, 3.0]


def test_later_and_older_transfers_are_ignored():
    base = s(0.0, 4.0, 0.0)
    assert look(base, e((0, 1, T + 1440), (0, 1, T - 2 * 1440 - 1))) == base["score"].tolist()


def test_a_day_the_first_model_learned_from_is_refused():
    with pytest.raises(ValueError, match="learned"):
        blend.second_look(s(0.0, 1.0), e((0, 1, T)), weight=0.5, learned_before="2022-09-10")


def test_labels_are_refused():
    with pytest.raises(ValueError, match="label"):
        blend.second_look(s(0.0, 1.0).assign(label=1), e((0, 1, T)), weight=0.5, learned_before="2022-09-09")


def test_against_a_slow_version_on_random_data():
    rng = np.random.default_rng(0)
    n = 200
    base = s(*rng.normal(size=n))
    edges = pd.DataFrame({"src": rng.integers(0, n, 500), "dst": rng.integers(0, n, 500), "t": T + rng.integers(-4000, 2000, 500)})
    v, mid = base["score"].to_numpy(), float(np.median(base["score"]))
    want = v.copy()
    for a in range(n):
        near = {int(y if x == a else x) for x, y, t in edges.to_numpy() if a in (x, y) and x != y and T - 2880 <= t < T + 1440} - {3, 4}
        best = max((v[p] - mid for p in near), default=0)
        want[a] += 0.5 * max(0, best)
    assert look(base, edges, hubs={3, 4}) == pytest.approx(want.tolist())
