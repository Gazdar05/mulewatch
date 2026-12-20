"""Day 14: the parts of the GNN training code that need no torch (src/mulewatch/gnn.py).

Settings file, the fitting-day rule, the loss weight, the seeded day order, shuffled labels, the
stability filter, the D3 path rule, the holdout report and the run log. Each test was proved by a
planted bug that made it fail (docs/gnn_definition.md, "Tests and planted bugs").
The torch parts (the model, training, scoring) are in tests/test_gnn_torch.py.
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mulewatch import gnn, model

ROOT = Path(__file__).resolve().parents[1]
D = pd.Timestamp


# ---------------------------------------------------------------- settings (configs/gnn.toml)

def test_committed_config_loads_and_is_valid():
    cfg = gnn.load_config(ROOT / "configs" / "gnn.toml")
    assert cfg["model"]["aggr"] in gnn.AGGRS
    assert cfg["path"]["main"] in gnn.PATHS + ("undecided",)
    assert cfg["train"]["precision"] in gnn.PRECISIONS


def test_config_fanout_is_the_fixed_neighbour_budget():
    """The budget of 25 per direction per step is frozen (docs/gnn_neighbour_budget.json)."""
    cfg = gnn.load_config(ROOT / "configs" / "gnn.toml")
    budget = json.loads((ROOT / "docs" / "gnn_neighbour_budget.json").read_text(encoding="utf-8"))
    steps = budget["neighbour_budget"]["per_direction_per_step"]
    assert cfg["path"]["fanout_per_step"] == steps[0] == steps[1]
    assert gnn.fanout(cfg) == tuple(steps)
    assert gnn.fanout(gnn.with_settings(cfg, layers=3)) == (steps[0],) * 3  # one budget per step


def _cfg(tmp_path, text):
    p = tmp_path / "g.toml"
    p.write_text(text, encoding="utf-8")
    return p


def test_config_refuses_unknown_missing_and_bad_values(tmp_path):
    good = (ROOT / "configs" / "gnn.toml").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="unknown"):
        gnn.load_config(_cfg(tmp_path, good + "\n[extra]\nx = 1\n"))
    with pytest.raises(ValueError, match="aggr"):
        gnn.load_config(_cfg(tmp_path, good.replace('aggr = "sum"', 'aggr = "max"')))
    with pytest.raises(ValueError, match="missing"):
        gnn.load_config(_cfg(tmp_path, re.sub(r"^patience = 40.*\n", "", good, count=1, flags=re.M)))
    with pytest.raises(ValueError, match="hidden"):
        gnn.load_config(_cfg(tmp_path, good.replace("hidden = 64", "hidden = 64.5")))


def test_with_settings_copies_checks_and_changes_the_checksum():
    cfg = gnn.load_config(ROOT / "configs" / "gnn.toml")
    other = gnn.with_settings(cfg, hidden=128, path="sampled", lr=3e-4)
    assert cfg["model"]["hidden"] == 64 and other["model"]["hidden"] == 128  # original untouched
    assert other["path"]["main"] == "sampled" and other["train"]["lr"] == 3e-4
    assert gnn.config_checksum(cfg) != gnn.config_checksum(other)
    assert gnn.config_checksum(cfg) == gnn.config_checksum(gnn.with_settings(cfg))
    with pytest.raises(ValueError):
        gnn.with_settings(cfg, aggr="max")
    with pytest.raises(KeyError):
        gnn.with_settings(cfg, colour="red")


# ---------------------------------------------------------------- which days may be fitted and checked

def test_fit_days_must_be_train_learning_days_and_the_check_day_later():
    gnn.check_fit_days([D("2022-09-03"), D("2022-09-04"), D("2022-09-05")], D("2022-09-06"))
    gnn.check_fit_days([D(f"2022-09-0{d}") for d in (3, 4, 5, 6)], None)  # the final fit
    with pytest.raises(model.LeakageError, match="outside"):
        gnn.check_fit_days([D("2022-09-03"), D("2022-09-07")], None)  # a validation day
    with pytest.raises(model.LeakageError, match="outside"):
        gnn.check_fit_days([D("2022-09-02")], D("2022-09-06"))  # Sep 2 has no full history
    with pytest.raises(model.LeakageError, match="outside"):
        gnn.check_fit_days([D("2022-09-03")], D("2022-09-08"))  # check on validation
    with pytest.raises(model.LeakageError, match="after"):
        gnn.check_fit_days([D("2022-09-03"), D("2022-09-06")], D("2022-09-06"))  # checked on a fitted day
    with pytest.raises(model.LeakageError, match="after"):
        gnn.check_fit_days([D("2022-09-05")], D("2022-09-04"))  # checked on an earlier day


def test_pos_weight_counts_only_the_fitting_seeds():
    fit = pd.DataFrame({"node_id": range(6), "day": D("2022-09-03"), "label": [1, 0, 0, 0, 0, 1]})
    assert gnn.pos_weight(fit) == 2.0
    with pytest.raises(model.LeakageError):
        gnn.pos_weight(fit.assign(day=D("2022-09-07")))
    with pytest.raises(ValueError, match="no positive"):
        gnn.pos_weight(fit.assign(label=0))


def test_day_order_is_seeded_and_changes_between_epochs():
    a = [gnn.day_order(4, seed=0, epoch=e) for e in range(6)]
    assert a == [gnn.day_order(4, seed=0, epoch=e) for e in range(6)]
    assert all(sorted(o) == [0, 1, 2, 3] for o in a)
    assert len({tuple(o) for o in a}) > 1  # not the same order every epoch
    assert a != [gnn.day_order(4, seed=1, epoch=e) for e in range(6)]


def test_shuffled_labels_keep_the_count_and_move_the_positives():
    labels = [np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32), np.array([0, 0, 1, 1, 0, 0], dtype=np.float32)]
    out = gnn.shuffled_label_arrays(labels, seed=3)
    assert [len(o) for o in out] == [8, 6]
    assert sum(o.sum() for o in out) == 3
    assert any(not np.array_equal(a, b) for a, b in zip(labels, out))
    assert all(np.array_equal(a, b) for a, b in zip(out, gnn.shuffled_label_arrays(labels, seed=3)))
    assert labels[0][0] == 1 and labels[1][2] == 1  # the inputs are not changed


# ---------------------------------------------------------------- the stability filter (D5)

STABLE = [1.0, 0.8, 0.7, 0.65, 0.6, 0.6, 0.58, 0.57]


def test_stability_passes_a_normal_run():
    assert gnn.stability(STABLE, np.array([-4.0, 2.0, 9.5]), max_abs_score=30, diverge_ratio=2) == (True, "")


@pytest.mark.parametrize("losses, scores, why", [
    (STABLE[:-1] + [float("nan")], [0.0, 1.0], "loss"),
    (STABLE, [0.0, float("inf")], "score"),
    (STABLE, [0.0, -31.0], "exploding"),
    ([1.0, 0.5, 0.4, 2.0, 2.0, 2.0, 2.0, 2.0], [0.0, 1.0], "diverging"),
])
def test_stability_refuses(losses, scores, why):
    ok, reason = gnn.stability(losses, np.array(scores), max_abs_score=30, diverge_ratio=2)
    assert not ok and why in reason


# ---------------------------------------------------------------- the D3 path rule

def test_path_rule():
    assert gnn.path_rule({"pr_auc": 0.30, "pr_auc_low": 0.25}, {"pr_auc": 0.28, "pr_auc_low": 0.24}) == "full"
    # sampled is higher, but full is inside sampled's 95% range: the full batch wins
    assert gnn.path_rule({"pr_auc": 0.29, "pr_auc_low": 0.24}, {"pr_auc": 0.31, "pr_auc_low": 0.27}) == "full"
    assert gnn.path_rule({"pr_auc": 0.27, "pr_auc_low": 0.22}, {"pr_auc": 0.31, "pr_auc_low": 0.27}) == "full"
    # sampled clearly higher: sampled wins
    assert gnn.path_rule({"pr_auc": 0.20, "pr_auc_low": 0.16}, {"pr_auc": 0.31, "pr_auc_low": 0.27}) == "sampled"


# ---------------------------------------------------------------- the holdout report

def test_holdout_report_counts_new_accounts_from_the_fitting_seeds_only():
    fit = pd.DataFrame({"node_id": [1, 2, 3], "day": D("2022-09-05"), "label": [1, 0, 0]})
    check = pd.DataFrame({"node_id": [1, 2, 3, 4, 5, 6], "day": D("2022-09-06"), "label": [1, 1, 0, 0, 1, 0]})
    scores = np.array([9.0, 8.0, 1.0, 2.0, 7.0, 0.0])
    r = gnn.holdout_report(fit, check, scores, draws=20)
    assert r["positives"] == 3 and r["base_rate"] == 0.5
    assert r["known_positives"] == 1 and r["new_positives"] == 2  # account 1 was positive on Sep 5
    assert r["pr_auc"] == 1.0 and r["pr_auc_new"] == 1.0
    assert r["max_abs_score"] == 9.0
    assert r["pr_auc_low"] <= r["pr_auc"] <= r["pr_auc_high"]


def test_holdout_report_refuses_scores_of_the_wrong_length():
    fit = pd.DataFrame({"node_id": [1], "day": D("2022-09-05"), "label": [1]})
    check = pd.DataFrame({"node_id": [1, 2], "day": D("2022-09-06"), "label": [1, 0]})
    with pytest.raises(ValueError):
        gnn.holdout_report(fit, check, np.array([1.0]), draws=0)


# ---------------------------------------------------------------- the run log (docs/results/gnn_runs.csv)

def _row(run_id="r1", **extra):
    row = {c: 0 for c in gnn.RUN_COLUMNS}
    return row | {"run_id": run_id} | extra


def test_run_log_appends_and_refuses_bad_rows(tmp_path):
    path = tmp_path / "runs.csv"
    gnn.append_run(path, _row("a"))
    gnn.append_run(path, _row("b"))
    got = pd.read_csv(path)
    assert list(got.columns) == list(gnn.RUN_COLUMNS) and got["run_id"].tolist() == ["a", "b"]
    with pytest.raises(ValueError, match="already"):
        gnn.append_run(path, _row("a"))  # a run is never silently replaced
    with pytest.raises(ValueError, match="columns"):
        gnn.append_run(path, _row("c", surprise=1))
    bad = _row("d")
    del bad["seed"]
    with pytest.raises(ValueError, match="columns"):
        gnn.append_run(path, bad)


def test_run_log_records_what_reproduces_a_run():
    for must in ("run_id", "kind", "git_commit", "config_sha256", "edges_sha256", "seeds_sha256", "seed",
                 "path", "hidden", "layers", "aggr", "lr", "best_epoch", "epochs_run", "seconds", "peak_mib",
                 "pos_weight", "pr_auc", "pr_auc_low", "pr_auc_high", "pr_auc_new", "stable"):
        assert must in gnn.RUN_COLUMNS


# ---------------------------------------------------------------- Day 15: the 8 tries (D5)

def _grid(scores, stable=None):
    """16 fake grid rows in the order of the real grid: hidden, layers, aggr, lr."""
    import itertools

    keys = list(itertools.product((64, 128), (2, 3), ("sum", "mean"), (1e-3, 3e-4)))
    return pd.DataFrame([{"run_id": f"g{i}", "hidden": h, "layers": l, "aggr": a, "lr": lr, "pr_auc": s,
                          "stable": True if stable is None else stable[i]}
                         for i, ((h, l, a, lr), s) in enumerate(zip(keys, scores))])


def test_pick_tries_takes_the_top_8_when_they_differ_by_more_than_seed_noise():
    grid = _grid([0.50 - 0.01 * i for i in range(16)])  # the top 8 span 0.07
    chosen, why = gnn.pick_tries(grid, seed_noise=0.015)
    assert chosen["run_id"].tolist() == [f"g{i}" for i in range(8)]
    assert why["rule"] == "top 8" and why["top8_span"] == pytest.approx(0.07) and why["seed_noise"] == 0.015
    assert "wider" in why["reason"]


def test_pick_tries_covers_every_shape_when_the_top_8_are_within_seed_noise():
    grid = _grid([0.500 - 0.001 * i for i in range(16)])  # the top 8 span 0.007: near-copies
    chosen, why = gnn.pick_tries(grid, seed_noise=0.015)
    shapes = set(zip(chosen["hidden"], chosen["layers"], chosen["aggr"]))
    assert len(chosen) == 8 and len(shapes) == 8  # one try per width x layers x aggregation
    assert why["rule"] == "diverse" and "within" in why["reason"]
    assert (chosen["lr"] == 1e-3).all()  # the better learning rate of each shape


def test_pick_tries_leaves_out_unstable_settings_and_needs_8():
    stable = [i != 0 for i in range(16)]  # the best score is unstable
    chosen, _ = gnn.pick_tries(_grid([0.50 - 0.01 * i for i in range(16)], stable), seed_noise=0.015)
    assert "g0" not in set(chosen["run_id"]) and len(chosen) == 8
    with pytest.raises(ValueError, match="8"):
        gnn.pick_tries(_grid([0.5] * 16, [i < 7 for i in range(16)]), seed_noise=0.015)


# ---------------------------------------------------------------- Day 15: rule P (D7)

def _tries(rows):
    return pd.DataFrame(rows, columns=["try", "layers", "hidden", "aggr", "lr", "pr_auc", "pr_auc_low"])


def test_rule_p_takes_the_simplest_try_at_or_above_the_lower_end_of_the_best():
    t = _tries([("best", 3, 128, "mean", 1e-3, 0.50, 0.47), ("simple", 2, 64, "mean", 1e-3, 0.47, 0.44),
                ("simplest, too low", 2, 64, "mean", 3e-3, 0.469, 0.44)])
    assert gnn.rule_p(t) == "simple"  # exactly at the lower end counts; just below does not
    assert gnn.rule_p(t[t["try"] != "simple"]) == "best"


def test_rule_p_order_is_layers_width_mean_before_sum_then_larger_rate():
    same = (0.5, 0.4)
    order = [("a", 2, 64, "mean", 1e-3), ("b", 2, 64, "mean", 3e-4), ("c", 2, 64, "sum", 1e-3),
             ("d", 2, 128, "mean", 1e-3), ("e", 2, 128, "sum", 3e-4), ("f", 3, 64, "mean", 1e-3)]
    t = _tries([row + same for row in order]).sample(frac=1, random_state=1)
    got = []
    while len(t):
        got.append(gnn.rule_p(t))
        t = t[t["try"] != got[-1]]
    assert got == ["a", "b", "c", "d", "e", "f"]


# ---------------------------------------------------------------- Day 15: do two fits agree (D8)

def _day_scores(n=300, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"node_id": list(range(n)) * 2, "day": [D("2022-09-07")] * n + [D("2022-09-08")] * n,
                         "score": rng.normal(size=2 * n)})


def test_fits_agree_needs_both_conditions():
    line = {"max_pr_auc_diff": 0.0015, "min_shared_top100": 95}
    a = _day_scores()
    ok = gnn.fits_agree(a, a.copy(), 0.4000, 0.4014, line)
    assert ok["agree"] and ok["shared_top100"] == 100 and ok["identical_scores"]
    assert not gnn.fits_agree(a, a.copy(), 0.4000, 0.4016, line)["agree"]  # PR-AUC too far apart
    b = a.copy()  # on the second day only, 10 accounts of the top 100 change
    day2 = b[b["day"] == D("2022-09-08")].sort_values("score", ascending=False)
    b.loc[day2.index[:10], "score"] = -99.0
    got = gnn.fits_agree(a, b, 0.4, 0.4, line)
    assert got["shared_top100"] == 90 and not got["agree"] and not got["identical_scores"]  # the worst day counts


def test_fits_agree_compares_the_same_rows_whatever_the_order():
    a = _day_scores()
    line = {"max_pr_auc_diff": 0.0015, "min_shared_top100": 95}
    assert gnn.fits_agree(a, a.sample(frac=1, random_state=2), 0.4, 0.4, line)["identical_scores"]
    with pytest.raises(ValueError, match="same account-days"):
        gnn.fits_agree(a, a.iloc[1:], 0.4, 0.4, line)


def test_the_agree_line_is_in_the_settings_file():
    cfg = gnn.load_config(ROOT / "configs" / "gnn.toml")
    assert cfg["agree"] == {"max_pr_auc_diff": 0.0015, "min_shared_top100": 95}


def test_adding_the_agree_line_changed_no_training_setting():
    """Every Day 14 grid row keeps its settings checksum once the [agree] section is left out."""
    runs = pd.read_csv(ROOT / "docs" / "results" / "gnn_runs.csv").query("kind == 'grid'")
    cfg = gnn.load_config(ROOT / "configs" / "gnn.toml")
    for r in runs.itertuples():
        c = gnn.with_settings(cfg, path=r.path, hidden=r.hidden, layers=r.layers, aggr=r.aggr, lr=r.lr)
        assert gnn.training_checksum(c) == r.config_sha256, r.run_id
