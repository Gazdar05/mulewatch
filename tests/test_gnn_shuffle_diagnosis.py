"""The label-free diagnosis of the GNN's shuffled check, on a toy graph without a GPU."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import diagnose_hi_medium_gnn_shuffle as d  # noqa: E402
import hi_medium_gnn as hg  # noqa: E402

from mulewatch import gnn_dev  # noqa: E402
from test_gnn_dev import N, fold  # noqa: E402


def test_every_untrained_network_is_another_one_and_none_sees_a_label():
    _, check = gnn_dev.graphs(fold(), N)
    assert check.y is None
    a, b = [dict(d.untrained_scores(check, 3, device="cpu")) for _ in range(2)]
    assert list(a) == [1000, 1001, 1002] and not set(a) & {*hg.SEEDS, *range(hg.SHUFFLES)}
    values = [s["score"].to_numpy() for s in a.values()]
    assert all(np.isfinite(v).all() and len(v) == N for v in values) and not np.array_equal(values[0], values[1])
    assert all(np.array_equal(a[s]["score"], b[s]["score"]) for s in a)


def test_the_summary_counts_against_the_frozen_line():
    t = pd.DataFrame({"pr_auc": [0.01, 0.03], "base_rate": 0.01})
    got = d.summary(t, pd.DataFrame({"pr_auc": [0.03, 0.01]}))
    assert got["untrained_mean_times_guessing"] == 2.0 and got["share_of_untrained_above_the_line"] == 0.5 and got["shuffled_highest"] == 0.03
