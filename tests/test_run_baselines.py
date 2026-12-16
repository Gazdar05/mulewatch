"""Tests for the results file written by scripts/run_baselines.py."""

import importlib.util
from pathlib import Path

import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_baselines.py"
spec = importlib.util.spec_from_file_location("run_baselines", SCRIPT)
run_baselines = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_baselines)


def rows(run, value):
    return pd.DataFrame({"run": run, "part": "validation", "view": ["all", "no hubs"], "pr_auc": value})


def test_rerun_replaces_its_own_rows_and_keeps_the_others(tmp_path):
    path = tmp_path / "results.csv"
    run_baselines.save_results(rows("a", 0.1), path)
    run_baselines.save_results(rows("b", 0.2), path)
    run_baselines.save_results(rows("a", 0.3), path)
    got = pd.read_csv(path)
    assert len(got) == 4
    assert got[got["run"] == "a"]["pr_auc"].tolist() == [0.3, 0.3]
    assert got[got["run"] == "b"]["pr_auc"].tolist() == [0.2, 0.2]


def test_script_offers_no_way_to_open_the_test():
    text = SCRIPT.read_text(encoding="utf-8")
    assert "unlock_reason" not in text and "argparse" not in text and "sys.argv" not in text
