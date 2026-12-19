"""Day 14: the pure parts of scripts/train_gnn.py (grid, D6 path choice, run names, hard stops)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import train_gnn as tg  # noqa: E402

from mulewatch import gnn  # noqa: E402


def test_grid_is_the_approved_16_settings():
    """D5: width {64,128} x layers {2,3} x aggregation {sum,mean} x learning rate {1e-3,3e-4}."""
    assert len(tg.GRID) == 16
    assert {tuple(sorted(s.items())) for s in tg.GRID} == {
        (("aggr", a), ("hidden", h), ("layers", l), ("lr", lr))
        for h in (64, 128) for l in (2, 3) for a in ("sum", "mean") for lr in (1e-3, 3e-4)}


def test_d6_runs_only_width_128_with_3_layers_sampled():
    assert tg.grid_path(dict(hidden=128, layers=3), "full") == "sampled"
    assert tg.grid_path(dict(hidden=128, layers=2), "full") == "full"
    assert tg.grid_path(dict(hidden=64, layers=3), "full") == "full"
    assert tg.grid_path(dict(hidden=128, layers=3), "sampled") == "sampled"


def test_every_run_gets_its_own_name():
    cfg = gnn.load_config(ROOT / "configs" / "gnn.toml")
    names = {tg.run_id("grid", gnn.with_settings(cfg, path=tg.grid_path(s, "full"), **s)) for s in tg.GRID}
    assert len(names) == 16
    assert tg.run_id("seeds", gnn.with_settings(cfg, path="full", seed=2)) == "seeds-full-h64-l2-sum-lr0.001-s2"


def test_hard_stops():
    ok = {"pr_auc": 0.30, "pr_auc_new": 0.20, "base_rate": 0.004}
    assert tg.stop_reasons(ok, "grid") == []
    assert tg.stop_reasons(ok | {"pr_auc": 0.71, "pr_auc_new": 0.5}, "grid")  # leakage line
    assert tg.stop_reasons(ok | {"pr_auc_new": 0.31}, "grid")  # new accounts above all accounts
    assert tg.stop_reasons(ok | {"pr_auc": 0.007}, "shuffled") == []  # under 2 x base rate
    assert tg.stop_reasons(ok | {"pr_auc": 0.008}, "shuffled")  # at 2 x base rate: stop


def test_the_script_never_names_validation_test_or_stress_data():
    text = (ROOT / "scripts" / "train_gnn.py").read_text(encoding="utf-8")
    for word in ('"validation"', '"test"', '"stress"', "unlock_reason"):
        assert word not in text
    assert tg.FIT_DAYS == ("2022-09-03", "2022-09-04", "2022-09-05") and tg.CHECK_DAY == "2022-09-06"


# ---------------------------------------------------------------- D11 as approved after the hard stop (2026-12-19)

def test_shuffled_check_uses_the_fixed_epochs_of_the_default_sampled_run(tmp_path):
    """Zayyan, 2026-12-19: shuffled labels are trained a fixed 27 epochs (the best epoch of the
    default sampled holdout run) and scored once, with no picking of epochs on Sep 6."""
    assert tg.fixed_epochs(tg.RUNS_CSV) == 27
    log = tmp_path / "runs.csv"
    log.write_text("run_id,best_epoch\npath-full-h64-l2-sum-lr0.001-s0,215\n"
                   "path-sampled-h64-l2-sum-lr0.001-s0,31\n", encoding="utf-8")
    assert tg.fixed_epochs(log) == 31


def test_only_shuffled_runs_meet_the_shuffled_stop_line():
    high = {"pr_auc": 0.0094, "pr_auc_new": 0.0094, "base_rate": 0.0037}
    assert tg.stop_reasons(high, "shuffled-fixed")  # the line applies
    assert tg.stop_reasons(high, "untrained") == []  # descriptive only: random weights, no label used
    lucky = high | {"pr_auc_new": 0.0101}  # chance can put new accounts above all accounts
    assert tg.stop_reasons(lucky, "grid") and tg.stop_reasons(lucky, "untrained") == []
    cfg = gnn.load_config(ROOT / "configs" / "gnn.toml")
    assert tg.run_id("shuffled-fixed", cfg) != tg.run_id("shuffled", cfg)
