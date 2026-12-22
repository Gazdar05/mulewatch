"""Release 2 trees: LightGBM with a starting score that matches the class weight (docs/release2_dev.md).

Release 1 weighted positives about 261 times while LightGBM started from the unweighted base rate, so its
first steps were far too large. Here `boost_from_average` is on only when nothing is weighted.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from mulewatch import features, partners

ALLOWED = (*features.FEATURES, *partners.COLUMNS)  # the only model inputs in release 2
WEIGHTS = {"none": lambda ratio: 1.0, "sqrt": np.sqrt, "full": lambda ratio: ratio}
SETTINGS = {"num_leaves", "min_child_samples", "learning_rate", "rounds", "bagging_fraction", "bagging_freq",
            "feature_fraction", "lambda_l2", "weight"}


class NotAllowed(ValueError):
    pass


def check_columns(columns) -> list[str]:
    columns = list(columns)
    bad = [c for c in columns if c not in ALLOWED]
    if bad or not columns or len(set(columns)) != len(columns):
        raise NotAllowed(f"not approved model inputs, or listed twice: {bad or columns[:3]}")
    return columns


def positive_weight(labels, kind: str) -> float:
    y = np.asarray(labels)
    if not y.sum():
        raise ValueError("no positive rows to learn from")
    return float(WEIGHTS[kind]((len(y) - y.sum()) / y.sum()))


def fit(rows: pd.DataFrame, columns, setting: dict, seed: int, before) -> lgb.Booster:
    """Learn from `rows` (with a label column); every row must be earlier than the day `before`."""
    columns = check_columns(columns)
    if set(setting) != SETTINGS:
        raise ValueError(f"settings differ: {sorted(set(setting) ^ SETTINGS)}")
    if pd.to_datetime(rows["day"]).max() >= pd.Timestamp(before):
        raise NotAllowed(f"a learning row is not earlier than {before}")
    s = dict(setting)
    rounds, kind = s.pop("rounds"), s.pop("weight")
    params = s | {"objective": "binary", "scale_pos_weight": positive_weight(rows["label"], kind),
                  "boost_from_average": kind == "none", "seed": seed, "deterministic": True,
                  "force_row_wise": True, "num_threads": 8, "verbose": -1}
    data = lgb.Dataset(rows[columns].to_numpy("float64"), label=rows["label"].to_numpy(), feature_name=columns)
    return lgb.train(params, data, num_boost_round=rounds)


def score(booster: lgb.Booster, rows: pd.DataFrame, columns) -> pd.DataFrame:
    columns = check_columns(columns)
    return rows[["node_id", "day"]].assign(score=booster.predict(rows[columns].to_numpy("float64"), raw_score=True))
