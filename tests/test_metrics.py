"""Tests for the Day 5 ruler. The small answers are worked out by hand in the comments."""

import numpy as np
import pandas as pd
import pytest

from mulewatch import metrics

D1, D2 = pd.Timestamp("2022-09-07"), pd.Timestamp("2022-09-08")


def truth(rows):
    """rows: (node_id, day, label, is_hub, listed, continuing)"""
    return pd.DataFrame(rows, columns=["node_id", "day", "label", "is_hub", "listed", "continuing"])


TRUTH = truth([
    (1, D1, 1, True, False, False),   # a hub that is positive on day 1
    (2, D1, 1, False, True, True),    # a listed, continuing positive
    (3, D1, 0, False, False, False),
    (4, D1, 0, False, False, False),
    (1, D2, 0, True, False, False),
    (2, D2, 1, False, True, False),
    (3, D2, 0, False, False, False),
])
SCORES = TRUTH[["node_id", "day"]].assign(score=[9.0, 5.0, 7.0, 1.0, 9.0, 8.0, 2.0])


def big(n=20_000, rate=0.02, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.random(n) < rate).astype(int), rng


# --- PR-AUC ---

def test_pr_auc_by_hand():
    # ranked 1,0,1,0: first hit at precision 1/1, second at 2/3; average = (1 + 2/3) / 2
    assert metrics.pr_auc([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]) == pytest.approx(5 / 6)


def test_pr_auc_counts_tied_scores_as_one_group():
    # top tie: 1 of 2 right; bottom tie: 2 of 4 right; average precision = 0.5 in any row order
    assert metrics.pr_auc([1, 0, 0, 1], [5, 5, 1, 1]) == pytest.approx(0.5)
    assert metrics.pr_auc([0, 1, 1, 0], [5, 5, 1, 1]) == pytest.approx(0.5)


def test_perfect_scorer_gets_one():
    y, _ = big()
    assert metrics.pr_auc(y, y) == pytest.approx(1.0)
    assert metrics.best_f1(y, y)[0] == pytest.approx(1.0)


def test_all_tied_scores_give_exactly_the_base_rate():
    y, _ = big()
    assert metrics.pr_auc(y, np.zeros(len(y))) == pytest.approx(y.mean())


def test_random_scorer_is_close_to_the_base_rate():
    y, rng = big()
    assert metrics.pr_auc(y, rng.random(len(y))) == pytest.approx(y.mean(), rel=0.25)


def test_inverted_scorer_is_far_worse_than_the_scorer_and_than_random():
    y, rng = big()
    s = y + rng.normal(0, 0.3, len(y))
    assert metrics.pr_auc(y, s) > 0.8
    assert metrics.pr_auc(y, -s) < y.mean()


def test_row_order_never_changes_a_result():
    y, rng = big()
    s = rng.integers(0, 5, len(y))  # many ties
    p = rng.permutation(len(y))
    assert metrics.pr_auc(y[p], s[p]) == pytest.approx(metrics.pr_auc(y, s), abs=1e-12)
    assert metrics.best_f1(y[p], s[p]) == pytest.approx(metrics.best_f1(y, s))
    assert metrics.top_k_hits(y[p], s[p], 100) == pytest.approx(metrics.top_k_hits(y, s, 100))


def test_no_positives_has_no_pr_auc():
    assert np.isnan(metrics.pr_auc([0, 0], [1, 2]))


# --- F1 ---

def test_best_f1_by_hand_and_its_cutoff():
    # flag scores >= 0.7: 3 flagged, 2 right, 2 exist: F1 = 2*2 / (3+2) = 0.8
    f1, cutoff = metrics.best_f1([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1])
    assert (f1, cutoff) == (pytest.approx(0.8), 0.7)


def test_f1_at_a_fixed_cutoff():
    # flag scores >= 0.8: 2 flagged, 1 right, 2 exist: F1 = 2*1 / (2+2) = 0.5
    assert metrics.f1_at([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1], 0.8) == pytest.approx(0.5)
    assert metrics.f1_at([1, 0], [0.9, 0.8], 99) == 0.0  # nobody flagged


# --- top K a day ---

def test_ties_share_the_last_places_of_the_list():
    # K=2: the top account is a hit; the last place is shared by 3 tied accounts, 1 positive: 1 + 1/3
    assert metrics.top_k_hits([1, 1, 0, 0], [9, 5, 5, 5], 2) == pytest.approx(4 / 3)


def test_top_k_per_day_by_hand():
    t = metrics.top_k_per_day(TRUTH.assign(score=SCORES["score"]), k=2).set_index("day")
    # day 1 list: accounts 1 (hit) and 3; day 2 list: accounts 1 and 2 (hit)
    assert t.loc[D1, ["hits", "precision", "recall", "ceiling"]].tolist() == [1, 0.5, 0.5, 1.0]
    assert t.loc[D2, ["hits", "precision", "recall", "ceiling"]].tolist() == [1, 0.5, 1.0, 1.0]


def test_ceiling_when_positives_exceed_the_budget():
    # 4 positives, budget 2: even a perfect list finds 2 of 4
    f = truth([(i, D1, int(i < 4), False, False, False) for i in range(10)])
    f["score"] = f["label"]
    r = metrics.top_k_per_day(f, k=2).iloc[0]
    assert (r["recall"], r["ceiling"], r["precision"], r["share_of_best"]) == (0.5, 0.5, 1.0, 1.0)


def test_ceiling_is_one_when_the_budget_exceeds_positives():
    f = truth([(i, D1, int(i < 2), False, False, False) for i in range(10)])
    f["score"] = f["label"]
    r = metrics.top_k_per_day(f, k=5).iloc[0]
    assert (r["recall"], r["ceiling"], r["precision"], r["share_of_best"]) == (1.0, 1.0, 0.4, 1.0)


# --- joining scores to the truth ---

def test_scores_are_matched_by_account_and_day_not_by_position():
    joined = metrics.join_scores(TRUTH, SCORES.iloc[::-1])
    assert joined["score"].tolist() == SCORES["score"].tolist()


@pytest.mark.parametrize("bad", [
    SCORES.iloc[:-1],                                              # a row is missing
    pd.concat([SCORES, SCORES.iloc[:1]]),                          # a row is there twice
    pd.concat([SCORES.iloc[:-1], SCORES.iloc[:1].assign(node_id=99)]),  # a row of another part
    SCORES.assign(score=[np.nan] + [1.0] * 6),                     # an account without a score
])
def test_wrong_score_rows_are_refused(bad):
    with pytest.raises(ValueError):
        metrics.join_scores(TRUTH, bad)


# --- evaluate ---

def test_evaluate_views_by_hand():
    r = metrics.evaluate(TRUTH, SCORES, ks=(1, 2), draws=0).set_index("view")
    assert list(r.index) == ["all", "2022-09-07", "2022-09-08", "no hubs",
                             "listed", "unlisted", "continuing", "other"]
    assert r.loc["all", "positives"] == 3 and r.loc["no hubs", "positives"] == 2
    # K=1 with hubs: the hub tops both days: 1 hit, then 0
    assert r.loc["all", "hits_1"] == 1 and r.loc["2022-09-08", "hits_1"] == 0
    # without hubs the list is refilled: day 1 gets account 3 (wrong), day 2 account 2 (right)
    assert r.loc["no hubs", "hits_1"] == 1
    # listed positives: account 2 on both days; K=2 finds only the day 2 one
    assert r.loc["listed", "recall_2"] == pytest.approx(0.5)
    assert r.loc["continuing", "recall_2"] == 0 and r.loc["other", "recall_2"] == 1


# --- Day 9: new versus known accounts (known = positive somewhere in the learning days) ---

def test_evaluate_without_known_is_unchanged():
    plain = metrics.evaluate(TRUTH, SCORES, ks=(1, 2), draws=0)
    again = metrics.evaluate(TRUTH, SCORES, ks=(1, 2), draws=0, known=None)
    pd.testing.assert_frame_equal(plain, again)
    assert "new accounts" not in set(plain["view"])


def test_evaluate_new_and_known_views_by_hand():
    r = metrics.evaluate(TRUTH, SCORES, ks=(1, 2), draws=0, known={1}).set_index("view")
    assert list(r.index) == ["all", "2022-09-07", "2022-09-08", "no hubs",
                             "new accounts", "new accounts, no hubs",
                             "listed", "unlisted", "continuing", "other", "known", "new"]
    # account 1 is known, so all its rows leave the "new accounts" view. What is left, ranked:
    # 8 (positive), 7, 5 (positive), 2, 1 -> hits at 1/1 and 2/3, PR-AUC = (1 + 2/3) / 2
    assert r.loc["new accounts", "pr_auc"] == pytest.approx(5 / 6)
    assert r.loc["new accounts", "positives"] == 2 and r.loc["new accounts", "rows"] == 5
    assert r.loc["new accounts, no hubs", "pr_auc"] == pytest.approx(5 / 6)
    # known positives: account 1 on day 1, which tops day 1 -> found at K=1
    assert r.loc["known", "positives"] == 1 and r.loc["known", "recall_1"] == 1
    # new positives: account 2 on days 1 and 2. K=1: account 1 tops both days -> 0 found.
    # K=2: day 1 list is accounts 1 and 3 (miss), day 2 list is accounts 1 and 2 (hit) -> 1 of 2
    assert r.loc["new", "recall_1"] == 0 and r.loc["new", "recall_2"] == pytest.approx(0.5)


def test_group_views_report_only_the_share_found():
    r = metrics.evaluate(TRUTH, SCORES, ks=(2,), draws=0).set_index("view")
    for view in ["listed", "unlisted", "continuing", "other"]:
        assert r.loc[view, ["pr_auc", "f1", "precision_2"]].isna().all()


def test_every_view_uses_the_one_cutoff():
    r = metrics.evaluate(TRUTH, SCORES, ks=(2,), draws=0).set_index("view")
    # >= 5 flags 5 rows, all 3 positives: F1 = 2*3 / (5+3) = 0.75
    assert r.loc["all", "f1"] == pytest.approx(0.75)
    assert (r["f1_cutoff"] == 5.0).all()


def test_the_test_part_needs_a_cutoff_chosen_earlier():
    with pytest.raises(ValueError, match="cut-off"):
        metrics.evaluate(TRUTH, SCORES, part="test", draws=0)
    r = metrics.evaluate(TRUTH, SCORES, part="test", cutoff=8.0, draws=0)
    assert r["f1_cutoff"].iloc[0] == 8.0


def test_stress_gives_only_the_share_of_positives_flagged():
    with pytest.raises(ValueError, match="stress"):
        metrics.evaluate(TRUTH, SCORES, part="stress", cutoff=8.0, draws=0)
    # cut-off 8 flags the hub (day 1) and account 2 (day 2): 2 of 3 positives
    assert metrics.stress_recall(TRUTH, SCORES, cutoff=8.0) == pytest.approx(2 / 3)


# --- bootstrap ---

def boot_frame(n=3000):
    y, rng = big(n, 0.05)
    f = truth([(i % (n // 2), D1 if i < n // 2 else D2, int(y[i]), False, False, False) for i in range(n)])
    return f.assign(score=y + rng.normal(0, 1, n))


def test_bootstrap_same_seed_same_range_and_it_brackets_the_score():
    f = boot_frame()
    a, b = (metrics.bootstrap(f, k=50, draws=100, seed=7) for _ in range(2))
    assert a == b
    assert a["pr_auc_low"] < metrics.pr_auc(f["label"], f["score"]) < a["pr_auc_high"]
    assert a != metrics.bootstrap(f, k=50, draws=100, seed=8)


def test_bootstrap_keeps_both_days_of_an_account_together():
    # one account is right on both days, the other wrong on both. Drawing whole accounts, each
    # day's list of 1 has the same hits, so the average per day is only ever 0 or 1, never 0.5
    f = truth([(1, d, 1, False, False, False) for d in (D1, D2)] +
              [(2, d, 0, False, False, False) for d in (D1, D2)]).assign(score=[2.0, 2.0, 1.0, 1.0])
    draws = metrics.bootstrap_draws(f, k=1, draws=50, seed=0)["hits"]
    assert set(draws) == {0.0, 1.0}
