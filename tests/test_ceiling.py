"""Release 3, step A: matching missed accounts with look-alike normal ones, and what a perfect ranking of named rings would give."""

import numpy as np
import pandas as pd
import pytest

from mulewatch import ceiling


def rows(n, seed=0):
    r = np.random.default_rng(seed)
    f = pd.DataFrame({c: r.integers(0, 3, n).astype(float) for c in ceiling.FORMAT_COUNTS})
    return f.assign(node_id=np.arange(n), out_count=r.integers(0, 9, n).astype(float), in_count=1.0,
                    max_usd_out=10 ** r.uniform(1, 5, n), max_usd_in=np.where(r.random(n) < 0.3, np.nan, 10 ** r.uniform(1, 5, n)))


def test_every_match_is_a_normal_account_of_the_same_kind_and_used_once():
    f = rows(20_000)
    pos, no = np.zeros(len(f), bool), np.zeros(len(f), bool)
    pos[:50], no[50:300] = True, True  # 50..299 are hubs or other positives: never a match
    m = ceiling.match(f, pos, ~pos & ~no, per=20, seed=1)
    kind = ceiling.kind(f).to_numpy()
    assert not set(m["row"]) & set(range(300)) and m["row"].is_unique
    assert (kind[m["row"]] == m["kind"]).all()
    assert (m.groupby("kind").size() <= 20 * pd.Series(kind[:50]).value_counts().reindex(m["kind"].unique())).all()


def test_matching_does_not_depend_on_the_order_of_asking_and_copes_with_no_match():
    f = rows(500)
    pos = np.zeros(500, bool)
    pos[0] = True
    assert ceiling.match(f, pos, np.zeros(500, bool), per=20, seed=0).empty
    a, b = (ceiling.match(f, pos, ~pos, per=5, seed=3) for _ in range(2))
    assert a.equals(b)


def test_roc_auc_by_hand_ties_count_half():
    assert ceiling.roc_auc([1, 1, 0, 0], [3, 1, 2, 1]) == pytest.approx((1 + 1 + 0 + 0.5) / 4)
    assert ceiling.roc_auc([1, 0], [5, 5]) == 0.5


def test_the_range_is_wide_for_noise_and_high_for_a_planted_signal():
    r = np.random.default_rng(0)
    y = np.repeat([1, 0], [200, 4000])
    unit = np.arange(len(y))
    noise, signal = r.normal(size=len(y)), r.normal(size=len(y)) + 2 * y
    low, high = ceiling.auc_range(y, noise, unit, draws=100)
    assert low < 0.5 < high and ceiling.auc_range(y, signal, unit, draws=100)[0] > 0.8


def test_verdict_words_follow_the_lines_fixed_before_measuring():
    assert ceiling.verdict(0.48, 0.58) == "looks normal"
    assert ceiling.verdict(0.66, 0.70) == "a usable difference"
    assert ceiling.verdict(0.55, 0.66) == ceiling.verdict(0.61, 0.64) == "a weak difference"


def test_perfect_named_rings_go_on_top_and_nobody_else_moves():
    s, label, listed = np.array([5.0, 1.0, 3.0, 2.0]), np.array([0, 1, 1, 0]), np.array([False, True, False, False])
    out = ceiling.perfect_on_named(s, label, listed)
    assert np.argsort(-out).tolist() == [1, 0, 2, 3]


def test_groups_add_up_to_all_positives():
    t = pd.DataFrame({"label": [1, 1, 1, 0], "listed": [True, True, False, False], "under_way": [True, False, False, False]})
    g = ceiling.groups(t)
    assert g.tolist() == ["named, already running", "named, new that day", "no named pattern", ""]
