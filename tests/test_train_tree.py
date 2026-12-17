"""Tests for the order and the column lists of scripts/train_tree.py (no data needed)."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from mulewatch import features

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train_tree.py"
spec = importlib.util.spec_from_file_location("train_tree", SCRIPT)
train_tree = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_tree)


def test_ablation_column_lists():
    sizes = {name: len(cols) for name, cols in train_tree.ABLATIONS.items()}
    assert sizes == {"A all 40": 40, "B without Day 8": 36, "C without in_partners_3d": 39,
                     "D Day 6 only": 30, "E without Day 7": 34, "F without money columns": 29}
    for cols in train_tree.ABLATIONS.values():
        assert set(cols) <= set(features.FEATURES) and len(set(cols)) == len(cols)
    assert "in_partners_3d" not in train_tree.ABLATIONS["C without in_partners_3d"]
    assert not {"best_match_3d", "max_usd_out", "usd_in"} & set(train_tree.ABLATIONS["F without money columns"])


def test_freeze_refuses_to_run_twice(tmp_path, monkeypatch):
    plan = tmp_path / "model_plan.json"
    plan.write_text("{}")
    monkeypatch.setattr(train_tree, "PLAN", plan)
    with pytest.raises(SystemExit, match="frozen"):
        train_tree.step_freeze()


def test_validation_steps_refuse_without_a_frozen_plan(tmp_path, monkeypatch):
    monkeypatch.setattr(train_tree, "PLAN", tmp_path / "missing.json")
    with pytest.raises(SystemExit, match="no frozen plan"):
        train_tree.load_plan()


def test_final_refuses_until_all_four_tries_are_logged(tmp_path, monkeypatch):
    log = tmp_path / "tuning_log.csv"
    pd.DataFrame({"try": ["15/200", "15/50", "63/200"], "num_leaves": [15, 15, 63], "min_leaf": [200, 50, 200],
                  "pr_auc": [0.1, 0.1, 0.1], "pr_auc_low": [0.05] * 3}).to_csv(log, index=False)
    monkeypatch.setattr(train_tree, "TUNING_CSV", log)
    plan = {"grid": [[15, 200], [15, 50], [63, 200], [63, 50]], "rounds": {"15/200": 1, "15/50": 2, "63/200": 3, "63/50": 4}}
    with pytest.raises(SystemExit, match="not all 4"):
        train_tree.chosen_setting(plan)


def test_write_csv_replaces_rows_with_the_same_key(tmp_path):
    path = tmp_path / "log.csv"
    train_tree.write_csv(pd.DataFrame({"try": ["a", "b"], "v": [1, 2]}), path, ["try"])
    train_tree.write_csv(pd.DataFrame({"try": ["a"], "v": [3]}), path, ["try"])
    assert pd.read_csv(path).sort_values("try")["v"].tolist() == [3, 2]
