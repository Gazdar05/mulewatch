"""Day 16: the GNN ablations (src/mulewatch/ablations.py, scripts/gnn_ablations.py), on toy data.

An ablation removes or changes one part and keeps the rest. These tests check that the named part is
really gone, that nothing else changed, and that transfer labels are only ever TRAIN targets.
Each test was proved by a planted bug that made it fail (docs/gnn_ablations.md).
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mulewatch import ablations, features, gnn, graph, metrics, model, sampling
from test_gnn_torch import SOURCES, cfg, toy_day

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gnn_ablations as ga  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None
needs_torch = pytest.mark.skipif(not HAS_TORCH, reason="torch not installed (CI)")
START = graph.day_index("2022-09-04") * graph.DAY_MINUTES


def days():
    return [toy_day("2022-09-03", 1), toy_day("2022-09-04", 2)], toy_day("2022-09-05", 3)


def learns(change=lambda g: g, **train_args) -> float:
    """PR-AUC on the toy check day after changing every graph the same way (guessing gets about 0.11)."""
    fit, check = days()
    fit, check, c = [change(g) for g in fit], change(check), cfg(path="sampled")
    net = gnn.train(fit, c, check_graph=check, **train_args).model
    return metrics.pr_auc(check.y.numpy(), gnn.score(net, check, c))


def same(a, b):
    return all(np.array_equal(a.data[sampling.NODE].x, b.data[sampling.NODE].x) and all(
        np.array_equal(a.data[et][k], b.data[et][k]) for k in ("edge_index", "edge_attr", "edge_time"))
        for et in sampling.EDGE_TYPES)


# ---------------------------------------------------------------- one part removed, the rest untouched

@needs_torch
def test_no_graph_keeps_the_inputs_and_drops_every_edge():
    g, before = toy_day("2022-09-03", 1), toy_day("2022-09-03", 1)
    out = ablations.no_graph(g)
    for et in sampling.EDGE_TYPES:
        assert out.data[et].edge_index.shape == (2, 0) and out.data[et].edge_attr.shape == (0, len(graph.EDGE_FEATURES))
    assert np.array_equal(out.data[sampling.NODE].x, g.data[sampling.NODE].x)
    assert same(g, before)  # the original graph is not changed
    assert learns(ablations.no_graph) < 0.5  # only the graph shows who was paid by a source


@needs_torch
def test_one_direction_drops_only_the_other_direction():
    g = toy_day("2022-09-03", 1)
    out = ablations.one_direction(g, sampling.SENDS)
    assert out.data[sampling.REV].edge_index.shape == (2, 0)
    assert np.array_equal(out.data[sampling.SENDS].edge_index, g.data[sampling.SENDS].edge_index)
    assert learns(lambda g: ablations.one_direction(g, sampling.SENDS)) > 0.9  # hears from its payers: enough
    assert learns(lambda g: ablations.one_direction(g, sampling.REV)) < 0.5  # hears from payees only: not enough


@needs_torch
def test_no_edge_inputs_sets_them_to_zero_and_keeps_the_edges():
    g, before = toy_day("2022-09-03", 1), toy_day("2022-09-03", 1)
    out = ablations.no_edge_inputs(g)
    for et in sampling.EDGE_TYPES:
        assert not out.data[et].edge_attr.any() and out.data[et].edge_attr.shape == g.data[et].edge_attr.shape
        assert np.array_equal(out.data[et].edge_index, g.data[et].edge_index)
        assert np.array_equal(out.data[et].edge_time, g.data[et].edge_time)  # still checked for the cut-off
    assert same(g, before)


@needs_torch
def test_no_tree_columns_keeps_only_active_today():
    g, before = toy_day("2022-09-03", 1), toy_day("2022-09-03", 1)
    x = ablations.no_tree_columns(g).data[sampling.NODE].x.numpy()
    keep = graph.NODE_INPUTS.index("active_today")
    assert np.array_equal(x[:, keep], g.data[sampling.NODE].x.numpy()[:, keep])
    assert not np.delete(x, keep, axis=1).any()  # the 40 columns and their 10 empty flags
    assert len(graph.NODE_INPUTS) == len(features.FEATURES) + 10 + 1
    assert same(g, before)


@needs_torch
def test_ego_marks_exactly_the_seeds_of_the_batch():
    import torch

    g = toy_day("2022-09-03", 1)
    net = ablations.ego_model(cfg(path="sampled"))
    seen = []
    net.net.forward = lambda b: seen.append(b.data[sampling.NODE].x) or torch.zeros(len(b.seed_pos))
    b = next(iter(sampling.sampled_batches(g, (25, 25), 64)))
    width = b.data[sampling.NODE].x.shape[1]
    net(b)
    mark = seen[0][:, -1]
    assert seen[0].shape[1] == width + 1 and b.data[sampling.NODE].x.shape[1] == width  # the batch itself is unchanged
    assert set(torch.nonzero(mark).flatten().tolist()) == set(b.seed_pos.tolist()) and mark.max() == 1


# ---------------------------------------------------------------- transfers as targets (roll-up to accounts)

def transfers():
    """Day D = Sep 4. Seeds: accounts 1, 2, 3. Account 9 is a hub (never a seed)."""
    rows = [(10, 1, 2, START - 1), (11, 1, 2, START), (12, 9, 3, START + 5), (13, 9, 8, START + 6),
            (14, 3, 3, START + 1439), (15, 2, 1, START + 1440)]
    return pd.DataFrame(rows, columns=["row_id", "src", "dst", "t"]).assign(
        usd=10.0, payment_format="ACH", self_transfer=lambda f: f["src"] == f["dst"])


def test_targets_are_the_transfers_of_day_d_that_touch_a_seed():
    labels = pd.DataFrame({"row_id": [15, 14, 13, 12, 11, 10], "label": [1, 0, 1, 1, 0, 1]})
    t = ablations.transfer_targets(transfers(), "2022-09-04", [1, 2, 3], labels)
    assert t["row_id"].tolist() == [11, 12, 14]  # not yesterday's, not tomorrow's, not hub-to-stranger
    assert t["pairs"].tolist() == [[1, 9, 3], [2, 3, 3]]
    assert t["y"].tolist() == [0, 1, 0]  # matched by row_id, not by position
    assert t["attr"].shape == (3, len(graph.EDGE_FEATURES))
    with pytest.raises(ValueError, match="label"):
        ablations.transfer_targets(transfers(), "2022-09-04", [1, 2, 3], labels[labels["row_id"] != 12])


def test_transfer_labels_are_targets_on_train_learning_days_only():
    labels = pd.DataFrame({"row_id": range(10, 16), "label": 0})
    for day in ("2022-09-07", "2022-09-02", "2022-09-09"):
        with pytest.raises(model.LeakageError):
            ablations.transfer_targets(transfers(), day, [1, 2, 3], labels)
    import inspect

    code = inspect.getsource(ablations.transfer_labels)
    assert 'load_split("train"' in code and "part" not in inspect.signature(ablations.transfer_labels).parameters


def test_roll_up_gives_each_account_its_most_suspicious_transfer():
    pairs = np.array([[1, 9, 3, 1], [2, 3, 3, 3]])
    got = ablations.roll_up(pairs, np.array([0.1, 0.7, 0.2, 0.4]), [1, 2, 3])
    assert got.tolist() == [0.4, 0.1, 0.7]  # sent or received, the same rule as the account-day label
    with pytest.raises(ValueError, match="no transfer"):
        ablations.roll_up(pairs, np.zeros(4), [1, 2, 3, 4])


def toy_task(day, seed, positives=30):
    """The toy day with a transfer label: a transfer sent by a source is laundering."""
    g = toy_day(day, seed, positives)
    s = g.data[sampling.SENDS]
    edges = pd.DataFrame({"row_id": range(s.edge_index.shape[1]), "src": s.edge_index[0], "dst": s.edge_index[1],
                          "t": s.edge_time, "usd": 10.0, "payment_format": "ACH", "self_transfer": False})
    labels = edges[["row_id"]].assign(label=(edges["src"] < SOURCES).astype(int))
    return ablations.transfer_task(g, ablations.transfer_targets(edges, day, g.seed_index.tolist(), labels))


@needs_torch
def test_transfer_model_learns_the_toy_and_scores_accounts():
    fit = [toy_task("2022-09-03", 1), toy_task("2022-09-04", 2, positives=60)]  # a different share on each day
    check, c = toy_task("2022-09-05", 3), cfg(path="sampled")
    r = gnn.train(fit, c, check_graph=check, **ablations.transfer_training(fit))
    y = np.concatenate([t.target_y.numpy() for t in fit])
    assert r.pos_weight == pytest.approx((len(y) - y.sum()) / y.sum())  # counted on the fitting transfers
    s = ablations.score_accounts(r.model, check, c)
    assert s.shape == (len(check.seed_index),)
    assert metrics.pr_auc(check.y.numpy(), s) > 0.9
    tight = cfg(path="sampled", fanout_per_step=1)  # a budget of 1: the sampler really has to pick
    assert np.array_equal(ablations.score_accounts(r.model, check, tight), ablations.score_accounts(r.model, check, tight))


@needs_torch
def test_transfer_batches_pair_every_target_with_its_own_label_and_inputs():
    import torch

    task = toy_task("2022-09-03", 1)
    task.target_attr[:, 0] = torch.arange(len(task.target_y))  # a name for each target
    seen = []
    for b in ablations.transfer_batches(task, cfg(path="sampled"), seed=5, shuffle=True):
        ids = b.data["target_attr"][:, 0].long()
        nodes = b.data[sampling.NODE].n_id[b.seed_pos]
        assert torch.equal(nodes, task.pairs[:, ids]) and torch.equal(b.y, task.target_y[ids])
        for et in sampling.EDGE_TYPES:  # no label anywhere the model reads
            assert set(b.data[et].keys()) <= {"edge_index", "edge_attr", "edge_time", "e_id", "edge_label_index", "input_id",
                                              "num_sampled_edges"}
        seen += ids.tolist()
    assert sorted(seen) == list(range(len(task.target_y)))


# ---------------------------------------------------------------- the list, and what stays frozen

def test_the_list_is_the_approved_one():
    names = {n for n in ga.ablation_list({"layers": 2, "epochs": 13}) if not n.startswith("shuffled")}
    assert names == {"base", "base seed 1", "base seed 2", "no graph", "1 layer", "3 layers", "budget 10", "budget all",
                     "no edge inputs", "no tree columns", "hears from payers only", "hears from payees only",
                     "growing graph", "ego ids", "transfers rolled up"}
    assert "2 layers" in ga.ablation_list({"layers": 3, "epochs": 13})
    assert "3 layers" not in ga.ablation_list({"layers": 3, "epochs": 13})


def test_the_shuffled_check_of_the_frozen_setting_is_fixed_length_and_meets_the_stop_line():
    """D11 the approved way: fixed epochs, scored once, and the stop line applies to the name it is logged under."""
    every = ga.ablation_list({"layers": 2, "epochs": 13})
    shuffled = {n: s for n, s in every.items() if "run" in s}
    assert [(s["run"], s["cfg"]) for s in shuffled.values()] == [({"shuffle_seed": i, "epochs": 13}, {"seed": i}) for i in range(3)]
    for name in shuffled:
        assert ga.tg.stop_reasons({"pr_auc": 0.0074, "pr_auc_new": 0.0, "base_rate": 0.0037}, name)
        assert not ga.tg.stop_reasons({"pr_auc": 0.0041, "pr_auc_new": 0.0042, "base_rate": 0.0037}, name)


def test_the_script_reads_train_only_and_never_the_frozen_budget_file_for_writing():
    text = (ROOT / "scripts" / "gnn_ablations.py").read_text(encoding="utf-8")
    for word in ('"validation"', '"test"', '"stress"', "unlock_reason", "2022-09-07", "gnn_neighbour_budget", "MODEL_FILE"):
        assert word not in text
    assert ga.CSV.name == "gnn_ablations.csv"  # its own log: the Day 14 log stays as the tries file recorded it


def test_growing_window_reaches_back_to_sep_1():
    assert [ga.window_of("growing", d) for d in ("2022-09-03", "2022-09-06")] == [3, 6]
    assert ga.window_of("3 days", "2022-09-06") == graph.WINDOW == 3
