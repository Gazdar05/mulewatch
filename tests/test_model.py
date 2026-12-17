"""Tests for the Day 9 tree model (src/mulewatch/model.py). Toy tables only, answers by hand.

Each test names the mistake it would catch. Two of them are the planted bugs of Day 9:
the class weight counted on rows outside Sep 3-6, and a validation row reaching the fit.
"""

import numpy as np
import pandas as pd
import pytest

from mulewatch import features, model

DAYS = pd.to_datetime(["2022-09-03", "2022-09-04", "2022-09-05", "2022-09-06"])
SEP2, SEP7 = pd.Timestamp("2022-09-02"), pd.Timestamp("2022-09-07")


def toy(accounts=200, days=DAYS, seed=0):
    """Learning rows: every account on every day, all 40 columns, a planted signal in usd_in."""
    rng = np.random.default_rng(seed)
    rows = pd.DataFrame([(a, d) for d in days for a in range(accounts)], columns=["node_id", "day"])
    for name in features.FEATURES:
        rows[name] = rng.random(len(rows))
    rows["label"] = (rows["usd_in"] > 0.9).astype("int8")  # about 10% positive
    return rows


def truth_for(rows, hubs=()):
    return rows[["node_id", "day", "label"]].assign(is_hub=rows["node_id"].isin(hubs),
                                                    listed=False, continuing=False)


SMALL = dict(num_leaves=4, min_leaf=5, rounds=20)


# --- inputs: only the 40 approved columns ---

def test_check_columns_accepts_the_40_approved_columns():
    assert model.check_columns(features.FEATURES) == list(features.FEATURES)


@pytest.mark.parametrize("bad", ["node_id", "day", "label", "is_hub", "listed", "continuing",
                                 "known", "bank", "account", "typology"])
def test_check_columns_refuses_banned_columns(bad):
    with pytest.raises(model.LeakageError):
        model.check_columns(list(features.FEATURES[:3]) + [bad])


def test_check_columns_refuses_unapproved_and_repeated_columns():
    with pytest.raises(model.LeakageError):
        model.check_columns(["usd_in", "usd_in_rounded"])
    with pytest.raises(model.LeakageError):
        model.check_columns(["usd_in", "usd_in"])
    with pytest.raises(model.LeakageError):
        model.check_columns([])


# --- learning rows: Sep 3-6, no hubs (option 2d-H2) ---

def test_learning_rows_keep_sep_3_to_6_and_drop_hubs():
    rows = toy(accounts=10, days=pd.to_datetime(["2022-09-01", "2022-09-02", *DAYS]))
    out = model.learning_rows(rows.drop(columns="label"), truth_for(rows, hubs=[0, 1]))
    assert sorted(out["day"].unique()) == list(DAYS)
    assert len(out) == 8 * 4 and not out["node_id"].isin([0, 1]).any()
    assert "label" in out and "is_hub" not in out


def test_learning_rows_refuse_rows_after_the_train_days():
    rows = toy(accounts=5, days=pd.to_datetime([*DAYS, SEP7]))
    with pytest.raises(model.LeakageError):
        model.learning_rows(rows.drop(columns="label"), truth_for(rows))


def test_learning_rows_refuse_features_and_truth_that_do_not_match():
    rows = toy(accounts=5)
    with pytest.raises(ValueError):
        model.learning_rows(rows.drop(columns="label").iloc[1:], truth_for(rows))


# --- class weight: negatives / positives of the fitting rows only (option 1c) ---

def test_class_weight_by_hand():
    rows = pd.DataFrame({"day": [DAYS[0]] * 4, "label": [1, 0, 0, 0]})
    assert model.class_weight(rows) == 3.0  # 3 negatives for 1 positive


@pytest.mark.parametrize("outside", [SEP2, SEP7])
def test_class_weight_refuses_rows_outside_sep_3_to_6(outside):
    # PLANTED BUG 1 target: a weight counted on validation (or Sep 1-2) rows must be refused
    rows = pd.DataFrame({"day": [DAYS[0], DAYS[0], outside], "label": [1, 0, 0]})
    with pytest.raises(model.LeakageError):
        model.class_weight(rows)


def test_class_weight_needs_a_positive():
    with pytest.raises(ValueError):
        model.class_weight(pd.DataFrame({"day": [DAYS[0]], "label": [0]}))


def test_fit_uses_the_weight_of_its_own_rows():
    rows = toy()
    booster = model.fit(rows, features.FEATURES, **SMALL)
    assert booster.params["scale_pos_weight"] == pytest.approx(model.class_weight(rows))


def test_fit_weight_ignores_the_early_stopping_rows():
    # the weight must come from the fitting rows (Sep 3-5 here), never from the check day too
    fit_rows, check_rows = model.holdout_parts(toy())
    check_rows = check_rows.assign(label=1)  # a very different rate, so a wrong count shows
    booster = model.fit(fit_rows, features.FEATURES, **SMALL, stop_rows=check_rows, stop_after=5)
    assert booster.params["scale_pos_weight"] == pytest.approx(model.class_weight(fit_rows))


# --- fit: never a validation row (planted bug 2) ---

def test_fit_refuses_a_validation_row():
    # PLANTED BUG 2 target: one Sep 7 row slipped into the fitting rows
    rows = toy()
    leaked = pd.concat([rows, rows.iloc[[0]].assign(day=SEP7)], ignore_index=True)
    with pytest.raises(model.LeakageError):
        model.fit(leaked, features.FEATURES, **SMALL)


def test_fit_refuses_early_stopping_on_validation_rows():
    fit_rows, check_rows = model.holdout_parts(toy())
    with pytest.raises(model.LeakageError):
        model.fit(fit_rows, features.FEATURES, **SMALL, stop_rows=check_rows.assign(day=SEP7))


def test_fit_refuses_early_stopping_rows_that_overlap_the_fit_days():
    rows = toy()
    with pytest.raises(model.LeakageError):
        model.fit(rows, features.FEATURES, **SMALL, stop_rows=rows)


def test_fit_refuses_a_banned_column():
    with pytest.raises(model.LeakageError):
        model.fit(toy(), ["usd_in", "node_id"], **SMALL)


# --- what the model does ---

def test_fit_finds_a_planted_signal():
    rows = toy()
    scores = model.score(model.fit(rows, features.FEATURES, **SMALL), rows, features.FEATURES)
    merged = rows.merge(scores, on=["node_id", "day"])
    assert merged.loc[merged["label"] == 1, "score"].min() > merged.loc[merged["label"] == 0, "score"].median()


def test_fit_is_identical_on_two_runs():
    rows = toy()
    a = model.score(model.fit(rows, features.FEATURES, **SMALL), rows, features.FEATURES)
    b = model.score(model.fit(rows, features.FEATURES, **SMALL), rows, features.FEATURES)
    assert np.array_equal(a["score"].to_numpy(), b["score"].to_numpy())
    assert model.score_checksum(a) == model.score_checksum(b)


def test_early_stopping_reports_the_best_round():
    fit_rows, check_rows = model.holdout_parts(toy())
    booster = model.fit(fit_rows, features.FEATURES, num_leaves=4, min_leaf=5, rounds=300,
                        stop_rows=check_rows, stop_after=20)
    assert 1 <= booster.best_iteration < 300


def test_score_gives_one_row_per_account_day():
    rows = toy(accounts=20)
    s = model.score(model.fit(toy(), features.FEATURES, **SMALL), rows, features.FEATURES)
    assert list(s.columns) == ["node_id", "day", "score"] and len(s) == len(rows)
    assert not s.duplicated(["node_id", "day"]).any()


def test_score_checksum_ignores_row_order_but_not_values():
    s = pd.DataFrame({"node_id": [1, 2], "day": [DAYS[0]] * 2, "score": [0.5, 0.25]})
    assert model.score_checksum(s) == model.score_checksum(s.iloc[::-1])
    assert model.score_checksum(s) != model.score_checksum(s.assign(score=[0.5, 0.26]))


# --- the TRAIN holdout and known accounts ---

def test_holdout_parts_fit_on_sep_3_to_5_and_check_sep_6():
    fit_rows, check_rows = model.holdout_parts(toy(accounts=5))
    assert sorted(fit_rows["day"].unique()) == list(DAYS[:3])
    assert list(check_rows["day"].unique()) == [DAYS[3]]


def test_known_accounts_by_hand():
    rows = pd.DataFrame({"node_id": [1, 1, 2, 3], "label": [0, 1, 0, 0]})
    assert model.known_accounts(rows) == {1}


# --- the two rules fixed in advance (docs/model_definition.md) ---

def holdout_table(infl):
    """infl: {(leaves, min_leaf): inflation}; best_round = leaves + min_leaf, only to tell them apart."""
    return pd.DataFrame([{"num_leaves": n, "min_leaf": m, "inflation": v, "best_round": n + m}
                         for (n, m), v in infl.items()])


def test_rule_h_allows_50_when_it_leans_at_most_10_percent_more_on_known_accounts():
    t = holdout_table({(15, 50): 0.100, (15, 200): 0.100, (15, 1000): 0.05,
                       (63, 50): 0.109, (63, 200): 0.100, (63, 1000): 0.05})  # 0.109 <= 1.10 x 0.100
    plan = model.rule_h(t)
    assert plan["min_leaf_50_allowed"] is True
    assert plan["grid"] == [(15, 200), (15, 50), (63, 200), (63, 50)]  # simplest first
    assert plan["rounds"] == {"15/200": 215, "15/50": 65, "63/200": 263, "63/50": 113}


def test_rule_h_falls_back_to_200_and_1000_when_50_leans_more():
    t = holdout_table({(15, 50): 0.100, (15, 200): 0.100, (15, 1000): 0.05,
                       (63, 50): 0.111, (63, 200): 0.100, (63, 1000): 0.05})  # 0.111 > 0.110
    plan = model.rule_h(t)
    assert plan["min_leaf_50_allowed"] is False
    assert plan["grid"] == [(15, 1000), (15, 200), (63, 1000), (63, 200)]


def test_rule_h_handles_a_negative_inflation():
    # 10% of the size of the 200 value: -0.010 allows up to -0.009, so -0.008 is refused
    t = holdout_table({(15, 50): -0.008, (15, 200): -0.010, (15, 1000): 0,
                       (63, 50): -0.020, (63, 200): -0.010, (63, 1000): 0})
    assert model.rule_h(t)["min_leaf_50_allowed"] is False


def test_rule_p_picks_the_simplest_try_inside_the_best_range():
    tries = pd.DataFrame([  # simplest first: 15/200, 15/50, 63/200, 63/50
        {"num_leaves": 15, "min_leaf": 200, "pr_auc": 0.26, "pr_auc_low": 0.23},
        {"num_leaves": 15, "min_leaf": 50, "pr_auc": 0.28, "pr_auc_low": 0.25},
        {"num_leaves": 63, "min_leaf": 200, "pr_auc": 0.29, "pr_auc_low": 0.26},
        {"num_leaves": 63, "min_leaf": 50, "pr_auc": 0.30, "pr_auc_low": 0.27}])
    # best is 63/50 (0.30, range from 0.27). 15/200 has 0.26 < 0.27; 15/50 has 0.28 >= 0.27
    assert model.rule_p(tries.sample(frac=1, random_state=1)) == (15, 50)


def test_rule_p_keeps_the_best_when_nothing_simpler_is_close():
    tries = pd.DataFrame([
        {"num_leaves": 15, "min_leaf": 200, "pr_auc": 0.10, "pr_auc_low": 0.08},
        {"num_leaves": 63, "min_leaf": 50, "pr_auc": 0.30, "pr_auc_low": 0.27}])
    assert model.rule_p(tries) == (63, 50)


# --- Day 10 additions ---

def test_raw_scores_rank_exactly_like_probabilities():
    rows = toy()
    b = model.fit(rows, features.FEATURES, **SMALL)
    p = model.score(b, rows, features.FEATURES)["score"]
    r = model.score(b, rows, features.FEATURES, raw=True)["score"]
    assert not np.allclose(p, r)  # different numbers ...
    assert (p.rank(method="min") == r.rank(method="min")).all()  # ... same order


def test_scores_ignore_reporting_tags_on_the_rows():
    # typology, listed, payment format, hub tag: present on the rows or not, changed or not, same scores
    rows = toy(accounts=30)
    b = model.fit(toy(), features.FEATURES, **SMALL)
    tagged = rows.assign(typology="CYCLE", listed=True, payment_format="ACH", is_hub=False)
    changed = tagged.assign(typology="UNLISTED", listed=False, payment_format="Cheque", is_hub=True)
    a, c = (model.score(b, t, features.FEATURES)["score"] for t in (tagged, changed))
    pd.testing.assert_series_equal(a, c)
    pd.testing.assert_series_equal(a, model.score(b, rows, features.FEATURES)["score"])


def test_fit_can_limit_tree_depth():
    b = model.fit(toy(), features.FEATURES, num_leaves=8, min_leaf=5, rounds=5, max_depth=3)
    assert b.params["max_depth"] == 3
    deepest = max(_depth(tree["tree_structure"]) for tree in b.dump_model()["tree_info"])
    assert deepest <= 3


def _depth(node):
    if "leaf_index" in node:
        return 0
    return 1 + max(_depth(node["left_child"]), _depth(node["right_child"]))


def test_shuffled_labels_keep_the_count_and_change_with_the_seed():
    rows = toy()
    a, b = model.shuffled_labels(rows, seed=1), model.shuffled_labels(rows, seed=2)
    assert a["label"].sum() == rows["label"].sum() and len(a) == len(rows)
    assert not a["label"].equals(rows["label"]) and not a["label"].equals(b["label"])
    assert a["label"].equals(model.shuffled_labels(rows, seed=1)["label"])  # same seed, same shuffle
    assert rows["label"].equals(toy()["label"])  # the input is not changed


def test_exact_lookup_by_hand():
    cols = ["usd_in", "out_count"]
    earlier = pd.DataFrame({"usd_in": [1.0, 1.0, 2.0, np.nan], "out_count": [3, 3, 3, 1], "label": [1, 0, 1, 1]})
    later = pd.DataFrame({"usd_in": [1.0, 2.0, 5.0, np.nan], "out_count": [3, 3, 3, 1]})
    # (1,3) seen twice, once positive -> 0.5; (2,3) once, positive -> 1; (5,3) never -> 0; (empty,1) once, positive -> 1
    assert model.exact_lookup_scores(earlier, later, cols).tolist() == [0.5, 1.0, 0.0, 1.0]
