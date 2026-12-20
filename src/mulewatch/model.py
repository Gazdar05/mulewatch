"""Day 9: the tree model (LightGBM). Decisions and plain-language reasons: docs/model_definition.md.

The tree learns from TRAIN account-days Sep 3-6 only, without the 15 hubs (they are still scored
and reported). Its inputs are the 40 approved columns in features.FEATURES and nothing else. The
one value learned from the rows, the class weight, comes from the rows being fitted. Every result
is measured with metrics.evaluate, the same ruler the rules used and the GNN will use.
"""

from __future__ import annotations

import hashlib

import lightgbm as lgb
import numpy as np
import pandas as pd

from mulewatch import features, splits

LEARN_START = features.FIRST_LEARN_DAY  # Sep 3: Sep 1-2 lack a full history (Day 6 decision)
LEARN_END = splits.TRAIN_END  # Sep 6, the last TRAIN day
HOLDOUT_DAY = "2022-09-06"  # TRAIN-only check: fit on Sep 3-5, score Sep 6
KEY = ["node_id", "day"]
SEED, THREADS = 0, 8
LEARNING_RATE = 0.05
BASE_PARAMS = {"objective": "binary", "learning_rate": LEARNING_RATE, "seed": SEED,
               "deterministic": True, "force_row_wise": True, "num_threads": THREADS,
               "feature_fraction": 1.0, "bagging_fraction": 1.0, "verbose": -1}

# Day 17b (tree v2): the only settings that may differ from tree v1 (docs/model_plan_v2.json, search_space).
EXTRA_SETTINGS = ("lambda_l2", "min_sum_hessian_in_leaf", "max_delta_step", "learning_rate")
TREE_V1_PR_AUC = 0.3929  # tree v1's frozen validation PR-AUC (docs/results/results.csv)


class LeakageError(ValueError):
    """Something that is not allowed to reach the model tried to."""


def check_columns(columns) -> list[str]:
    """The model inputs, checked: only approved feature columns, each once."""
    columns = list(columns)
    if not columns:
        raise LeakageError("no input columns")
    if len(set(columns)) != len(columns):
        raise LeakageError("a column is listed twice")
    bad = [c for c in columns if c not in features.FEATURES]
    if bad:
        raise LeakageError(f"not approved model inputs: {bad} (ids, days, labels and tags never are)")
    return columns


def _check_days(rows: pd.DataFrame, what: str) -> None:
    days = pd.to_datetime(rows["day"])
    if len(days) and (days.min() < pd.Timestamp(LEARN_START) or days.max() > pd.Timestamp(LEARN_END)):
        raise LeakageError(f"{what} include days outside {LEARN_START} to {LEARN_END}")


def learning_rows(train_features: pd.DataFrame, train_truth: pd.DataFrame) -> pd.DataFrame:
    """TRAIN rows the tree may learn from: Sep 3-6, hubs left out, with the label attached."""
    _check_days(train_features[train_features["day"] >= LEARN_START], "feature rows")
    truth = train_truth[KEY + ["label", "is_hub"]]
    rows = train_features.merge(truth, on=KEY, how="left", validate="one_to_one")
    if rows["label"].isna().any() or len(truth[truth["day"] >= LEARN_START]) != len(
            train_features[train_features["day"] >= LEARN_START]):
        raise ValueError("features and labels do not cover the same account-days")
    rows = rows[(rows["day"] >= LEARN_START) & ~rows["is_hub"].astype(bool)]
    return rows.drop(columns="is_hub").reset_index(drop=True)


def class_weight(rows: pd.DataFrame) -> float:
    """Negatives per positive, counted on the fitting rows (all inside Sep 3-6)."""
    _check_days(rows, "rows for the class weight")
    positives = int(rows["label"].sum())
    if positives == 0:
        raise ValueError("no positive rows to weight")
    return (len(rows) - positives) / positives


def holdout_parts(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The TRAIN-only check: (fit rows Sep 3-5, check rows Sep 6)."""
    day = pd.Timestamp(HOLDOUT_DAY)
    return rows[rows["day"] < day].reset_index(drop=True), rows[rows["day"] == day].reset_index(drop=True)


def _matrix(rows: pd.DataFrame, columns: list[str]) -> np.ndarray:
    return rows[columns].to_numpy(dtype="float64")  # empty stays NaN; LightGBM keeps it apart


def fit(rows: pd.DataFrame, columns, num_leaves: int, min_leaf: int, rounds: int,
        stop_rows: pd.DataFrame | None = None, stop_after: int = 100, max_depth: int = -1,
        extra: dict | None = None) -> lgb.Booster:
    """Fit one tree model. With stop_rows (later TRAIN days only), stop when they stop improving.
    extra: tree v2's regularisation (EXTRA_SETTINGS only); without it this is tree v1's recipe."""
    not_allowed = sorted(set(extra or {}) - set(EXTRA_SETTINGS))
    if not_allowed:
        raise ValueError(f"settings {not_allowed} may not be changed for tree v2")
    columns = check_columns(columns)
    _check_days(rows, "fitting rows")
    params = BASE_PARAMS | {"num_leaves": num_leaves, "min_child_samples": min_leaf, "max_depth": max_depth,
                            "scale_pos_weight": class_weight(rows)} | (extra or {})
    data = lgb.Dataset(_matrix(rows, columns), label=rows["label"].to_numpy(), feature_name=columns,
                       free_raw_data=False)
    if stop_rows is None:
        return lgb.train(params, data, num_boost_round=rounds)
    _check_days(stop_rows, "early-stopping rows")
    if pd.to_datetime(stop_rows["day"]).min() <= pd.to_datetime(rows["day"]).max():
        raise LeakageError("early-stopping rows must come after every fitting day")
    check = lgb.Dataset(_matrix(stop_rows, columns), label=stop_rows["label"].to_numpy(), reference=data)
    return lgb.train(params | {"metric": "average_precision"}, data, num_boost_round=rounds,
                     valid_sets=[check], callbacks=[lgb.early_stopping(stop_after, verbose=False)])


def score(booster: lgb.Booster, rows: pd.DataFrame, columns, raw: bool = False) -> pd.DataFrame:
    """node_id, day, score (higher = more suspicious), one row per account-day.

    raw=True gives the raw score (log-odds) instead of the probability: the same order, but very
    high scores do not round to exactly 1.0 and tie (Day 9, open item 3).
    """
    columns = check_columns(columns)
    best = booster.best_iteration or None
    s = booster.predict(_matrix(rows, columns), num_iteration=best, raw_score=raw)
    return rows[KEY].assign(score=s).reset_index(drop=True)


def score_checksum(scores: pd.DataFrame) -> str:
    """Same scores for the same account-days give the same text, whatever the row order."""
    s = scores.sort_values(KEY)
    h = hashlib.sha256()
    for name in KEY + ["score"]:
        h.update(s[name].to_numpy().astype("int64" if name != "score" else "float64").tobytes())
    return h.hexdigest()


def known_accounts(rows: pd.DataFrame) -> set:
    """Accounts positive on at least one of the given rows (for the new-versus-known report)."""
    return set(rows.loc[rows["label"] == 1, "node_id"].tolist())


def _simplest_first(settings) -> list[tuple[int, int]]:
    """Fewer leaves first; for equal leaves, the larger minimum leaf first."""
    return sorted(settings, key=lambda s: (s[0], -s[1]))


def rule_h(holdout: pd.DataFrame, margin: float = 0.10) -> dict:
    """Rule H (docs/model_definition.md): may the minimum leaf be 50, or only 200 and 1000?

    holdout: num_leaves, min_leaf, inflation, best_round from the Sep 3-5 to Sep 6 TRAIN check.
    50 is allowed when, for every leaf count, its inflation is at most that at 200 plus 10% of
    its size. Returns the validation grid (simplest first) and the frozen rounds of each setting.
    """
    t = holdout.set_index(["num_leaves", "min_leaf"])
    leaves = sorted(holdout["num_leaves"].unique().tolist())
    allowed = all(t.loc[(n, 50), "inflation"] <= t.loc[(n, 200), "inflation"] + margin * abs(t.loc[(n, 200), "inflation"])
                  for n in leaves)
    sizes = (50, 200) if allowed else (200, 1000)
    grid = _simplest_first([(int(n), m) for n in leaves for m in sizes])
    return {"min_leaf_50_allowed": bool(allowed), "grid": grid,
            "rounds": {f"{n}/{m}": int(t.loc[(n, m), "best_round"]) for n, m in grid}}


def rule_p(tries: pd.DataFrame) -> tuple[int, int]:
    """Rule P: the simplest try whose pooled PR-AUC reaches the low end of the best try's 95% range."""
    best = tries.loc[tries["pr_auc"].idxmax()]
    t = tries.set_index(["num_leaves", "min_leaf"])
    for n, m in _simplest_first(t.index.tolist()):
        if t.loc[(n, m), "pr_auc"] >= best["pr_auc_low"]:
            return int(n), int(m)
    raise AssertionError("unreachable: the best try always qualifies")


def headline_tree(v2_lower_end: float) -> str:
    """D17 (docs/block_conditions.md, committed before any tree v2 validation read): tree v2 is the
    headline tree only if the lower 95% end of its validation PR-AUC is ABOVE tree v1's 0.3929."""
    return "v2" if v2_lower_end > TREE_V1_PR_AUC else "v1"


def shuffled_labels(rows: pd.DataFrame, seed: int) -> pd.DataFrame:
    """A copy with the labels randomly reordered (same count of positives). A model fitted on it
    can only score like guessing; if it scores better, information is leaking from somewhere."""
    rng = np.random.default_rng(seed)
    return rows.assign(label=rng.permutation(rows["label"].to_numpy()))


def exact_lookup_scores(earlier: pd.DataFrame, later: pd.DataFrame, columns) -> np.ndarray:
    """For each later row: the share of positives among earlier rows with exactly the same values
    in `columns` (empty counts as a value), or 0 when no earlier row matches. A pure memory test."""
    columns = check_columns(columns)
    def keys(frame):
        return pd.util.hash_pandas_object(frame[columns].astype("float64").fillna(-9e18), index=False).to_numpy()
    rate = pd.Series(earlier["label"].to_numpy(), index=keys(earlier)).groupby(level=0).mean()
    return pd.Series(keys(later)).map(rate).fillna(0.0).to_numpy()
