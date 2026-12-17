"""The explainer's budget curve and PR curve agree with the official report code (made-up rows)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_explainer_curve as bc  # noqa: E402
from mulewatch import metrics, report  # noqa: E402


def toy(seed=0, n=400):
    rng = np.random.default_rng(seed)
    days = pd.to_datetime(np.where(np.arange(n) % 2, "2022-09-07", "2022-09-08"))
    label = (rng.random(n) < 0.08).astype(int)
    return pd.DataFrame({"node_id": np.arange(n), "day": days, "label": label,
                         "is_hub": np.arange(n) < 4, "listed": rng.random(n) < 0.5,
                         "score": rng.random(n) + label * rng.random(n)})


def test_curve_equals_report_budget_curve_without_ties():
    f = toy()
    ks = [1, 2, 5, 17, 60, 150, 300]
    mine = bc.curve(f, ks).set_index("k")
    official = report.budget_curve(f, ks=ks)
    official = official[official.view == "all"].set_index("k")
    for col in ["alerts", "hits", "precision", "recall", "ceiling", "recall_listed", "recall_unlisted"]:
        assert np.allclose(mine[col], official[col], equal_nan=True), col


def test_curve_equals_report_budget_curve_with_ties():
    f = toy()
    f["score"] = (f["score"] * 4).round() / 4      # many ties, inside and across days
    ks = [1, 2, 5, 17, 60, 150, 300]
    mine = bc.curve(f, ks).set_index("k")
    official = report.budget_curve(f, ks=ks)
    official = official[official.view == "all"].set_index("k")
    for col in ["alerts", "hits", "precision", "recall", "ceiling", "recall_listed", "recall_unlisted"]:
        assert np.allclose(mine[col], official[col], equal_nan=True), col


def test_pr_points_area_equals_pr_auc_with_ties():
    f = toy()
    f["score"] = (f["score"] * 4).round() / 4
    pts = bc.pr_points(f)
    area = float(np.sum(np.diff(np.r_[0.0, pts["recall"]]) * pts["precision"]))
    assert area == pytest.approx(metrics.pr_auc(f["label"], f["score"]), abs=1e-9)


def test_pr_points_area_equals_pr_auc():
    f = toy()
    pts = bc.pr_points(f)  # one point at every positive: the step area is exact
    area = float(np.sum(np.diff(np.r_[0.0, pts["recall"]]) * pts["precision"]))
    assert area == pytest.approx(metrics.pr_auc(f["label"], f["score"]), abs=1e-9)
    assert pts["recall"].is_monotonic_increasing


def test_grid_is_dense_then_sparse():
    g = bc.KS
    assert g[0] == 1 and g[-1] == 5000 and list(g[:200]) == list(range(1, 201))
    assert all(k in g for k in report.CURVE_KS)
