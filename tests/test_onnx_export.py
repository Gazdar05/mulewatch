"""Day 23: tree v2 exported to ONNX (src/mulewatch/onnx_export.py), on toy models only."""

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("onnxmltools")
import lightgbm as lgb  # noqa: E402

from mulewatch import onnx_export as ox  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 6))
    X[rng.uniform(size=X.shape) < 0.1] = np.nan  # empty values, as in the real features
    y = ((np.nan_to_num(X[:, 0]) + 0.5 * np.nan_to_num(X[:, 3]) + rng.normal(scale=0.5, size=3000)) > 0).astype(int)
    booster = lgb.train({"objective": "binary", "verbose": -1, "num_leaves": 15, "seed": 0, "deterministic": True},
                        lgb.Dataset(X, y), num_boost_round=60)
    return booster, X


def test_onnx_probabilities_match_lightgbm_on_a_toy_tree_with_empty_values(toy):
    booster, X = toy
    model = ox.convert(booster, X.shape[1])
    p_onnx = ox.probabilities(model, X)
    p_lgb = booster.predict(X)
    assert p_onnx.shape == p_lgb.shape
    assert np.max(np.abs(p_onnx - p_lgb)) < 1e-5


def test_compare_passes_inside_and_fails_outside_the_tolerance():
    a = np.array([0.1, 0.5, 0.9])
    assert ox.compare(a, a + 5e-5, 1e-4)["verdict"] == "PASS"
    out = ox.compare(a, a + np.array([0, 2e-4, 0]), 1e-4)
    assert out["verdict"] == "FAIL" and out["rows_over_tolerance"] == 1
    assert ox.compare(a, np.array([0.1, np.nan, 0.9]), 1e-4)["verdict"] == "FAIL"


def test_feeding_the_columns_in_another_order_is_caught(toy):
    booster, X = toy
    model = ox.convert(booster, X.shape[1])
    assert ox.compare(booster.predict(X), ox.probabilities(model, X[:, ::-1]), 1e-4)["verdict"] == "FAIL"


def test_the_rule_file_is_committed_unchanged_and_says_1e_4():
    rule = json.loads((ROOT / ox.RULE_FILE).read_text(encoding="utf-8"))
    assert rule["max_abs_diff"] == 1e-4
    assert ox.rule_problems(ROOT) == [], "the rule file must be committed and unchanged since"


def test_rule_problems_flags_an_edited_rule(tmp_path):
    assert ox.rule_text_problems('{"max_abs_diff": 0.0001}', '{"max_abs_diff": 0.001}')
    assert ox.rule_text_problems(None, '{"max_abs_diff": 0.0001}')  # never committed
    assert ox.rule_text_problems('{"a": 1}', '{"a": 1}') == []


def test_a_row_empty_in_both_counts_as_equal_and_a_one_sided_empty_fails():
    a = np.array([0.1, np.nan, 0.9])
    both = ox.compare(a, a.copy(), 1e-4)
    assert both["verdict"] == "PASS" and both["rows_over_tolerance"] == 0 and both["empty_mismatch"] == 0
    one = ox.compare(a, np.array([np.nan, np.nan, 0.9]), 1e-4)
    assert one["verdict"] == "FAIL" and one["empty_mismatch"] == 1
