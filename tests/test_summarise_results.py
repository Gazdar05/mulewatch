"""Tests for scripts/summarise_results.py: the readable table generated from results.csv."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "summarise_results.py"
spec = importlib.util.spec_from_file_location("summarise_results", SCRIPT)
sr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sr)


def results():
    rows = []
    for run, kind, pr in [("random", "floor", 0.0036), ("tree 15/200 (all 40)", "model", 0.3929)]:
        for view, value in [("all", pr), ("no hubs", pr + 0.001), ("new accounts", pr - 0.08 if kind == "model" else np.nan)]:
            rows.append({"run": run, "kind": kind, "part": "validation", "view": view, "pr_auc": value,
                         "pr_auc_low": value - 0.01, "pr_auc_high": value + 0.01, "f1": 0.4, "precision_100": 0.9,
                         "recall_100": 0.11, "ceiling_100": 0.1228})
    return pd.DataFrame(rows)


def test_headline_has_one_row_per_run_in_kind_order():
    t = sr.headline(results())
    assert list(t["run"]) == ["random", "tree 15/200 (all 40)"]
    tree = t.set_index("run").loc["tree 15/200 (all 40)"]
    assert tree["PR-AUC"] == "0.3929 (0.3829-0.4029)"
    assert tree["no hubs"] == "0.3939" and tree["new accounts"] == "0.3129"
    assert tree["recall at 100 / ceiling"] == "11.0% / 12.3%"


def test_missing_new_accounts_view_shows_a_dash():
    assert sr.headline(results()).set_index("run").loc["random", "new accounts"] == "-"


def test_render_says_where_the_numbers_come_from():
    text = sr.render(sr.headline(results()))
    assert "Generated from docs/results/results.csv" in text and "| tree 15/200 (all 40) |" in text
