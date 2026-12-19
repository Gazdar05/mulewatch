"""Day 14: the GNN model, its training loop and scoring (src/mulewatch/gnn.py), on toy graphs.

The toy world: 300 accounts with random inputs. Accounts 0-29 are "sources" (input 0 is set to 5).
Every other account is paid by 2 random non-sources; 30 of them are also paid by a source, and
those 30 are the positives. An account's own inputs say nothing about its label: only a model that
reads who paid it can find them. The seeds are accounts 30-299. Days are inside Sep 3-6.
Each test was proved by a planted bug that made it fail (docs/gnn_definition.md).
Skipped where torch is not installed (CI).
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mulewatch import gnn, graph, metrics, model, sampling

HAS_TORCH = importlib.util.find_spec("torch") is not None
pytestmark = pytest.mark.skipif(not HAS_TORCH, reason="torch not installed (CI)")
ROOT = Path(__file__).resolve().parents[1]
N, SOURCES, POSITIVES = 300, 30, 30


def toy_day(day: str, seed: int, positives: int = POSITIVES):
    import torch

    rng = np.random.default_rng(seed)
    x = rng.normal(size=(N, len(graph.NODE_INPUTS))).astype(np.float32)
    x[:SOURCES, 0] = 5.0
    others = np.arange(SOURCES, N)
    src, dst = [], []
    for v in others:
        for u in rng.choice(others[others != v], 2, replace=False):
            src.append(u), dst.append(v)
    positives = rng.choice(others, positives, replace=False)
    for v in positives:
        src.append(rng.integers(0, SOURCES)), dst.append(v)
    e = len(src)
    attr = np.zeros((e, len(graph.EDGE_FEATURES)), dtype=np.float32)
    attr[:, 0] = rng.normal(size=e)
    start = graph.day_index(day) * graph.DAY_MINUTES
    arrays = {"x": x, "edge_index": np.array([src, dst], dtype=np.int64), "edge_attr": attr,
              "edge_time": start + rng.integers(0, graph.DAY_MINUTES, e)}
    data = sampling.to_hetero(arrays)
    sampling.check_times(data, day, graph.WINDOW)
    y = np.isin(others, positives).astype(np.float32)
    return sampling.DayGraph(data, torch.from_numpy(others), torch.from_numpy(y), pd.Timestamp(day), graph.WINDOW)


def cfg(**changes):
    base = gnn.load_config(ROOT / "configs" / "gnn.toml")
    settings = dict(hidden=16, layers=2, lr=1e-2, precision="fp32", path="full", batch_size=64,
                    full_max_epochs=150, full_patience=30, sampled_max_epochs=30, sampled_patience=8)
    return gnn.with_settings(base, **(settings | changes))


def fit_and_check():
    return [toy_day("2022-09-03", 1), toy_day("2022-09-04", 2)], toy_day("2022-09-05", 3)


def check_pr_auc(net, g, c):
    return metrics.pr_auc(g.y.numpy(), gnn.score(net, g, c))


# ---------------------------------------------------------------- the model

def test_model_gives_one_score_per_seed_without_labels():
    fit, check = fit_and_check()
    c = cfg()
    net = gnn.build_model(c)
    unlabelled = sampling.DayGraph(check.data, check.seed_index, None, check.day, check.window)
    s = gnn.score(net, unlabelled, c)
    assert s.shape == (len(check.seed_index),) and np.isfinite(s).all()


def test_model_is_the_approved_design():
    """D2: GINE layers with edge inputs, one per direction, summed; an MLP head (docs/gnn_definition.md)."""
    from torch_geometric.nn import GINEConv, HeteroConv

    net = gnn.build_model(cfg(layers=3, aggr="mean"))
    assert len(net.convs) == 3
    for conv in net.convs:
        assert isinstance(conv, HeteroConv) and conv.aggr == "sum"
        assert set(conv.convs.keys()) == set(sampling.EDGE_TYPES)
        for c in conv.convs.values():
            assert isinstance(c, GINEConv) and c.aggr == "mean" and c.lin is not None  # edge inputs used


# ---------------------------------------------------------------- training

def test_gnn_learns_a_rule_only_the_graph_can_show():
    fit, check = fit_and_check()
    base_rate = float(check.y.mean())
    for path in ("full", "sampled"):
        c = cfg(path=path)
        result = gnn.train(fit, c, check_graph=check)
        assert check_pr_auc(result.model, check, c) > 0.9 > 5 * base_rate, path


def test_training_is_repeatable_and_the_seed_matters():
    fit, check = fit_and_check()
    a = gnn.score(gnn.train(fit, cfg(seed=0), epochs=5).model, check, cfg(seed=0))
    b = gnn.score(gnn.train(fit, cfg(seed=0), epochs=5).model, check, cfg(seed=0))
    c = gnn.score(gnn.train(fit, cfg(seed=1), epochs=5).model, check, cfg(seed=1))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_early_stopping_keeps_the_best_epoch():
    fit, check = fit_and_check()
    c = cfg(full_max_epochs=40, full_patience=5, lr=3e-2)
    r = gnn.train(fit, c, check_graph=check)
    scores = [h["check_pr_auc"] for h in r.history]
    assert r.best_epoch == int(np.argmax(scores)) + 1  # the first epoch with the highest check score
    assert r.epochs_run == len(r.history) <= r.best_epoch + 5
    assert check_pr_auc(r.model, check, c) == pytest.approx(max(scores), abs=1e-9)


def test_final_fit_runs_exactly_the_frozen_epochs():
    fit, check = fit_and_check()
    r = gnn.train(fit + [check], cfg(), epochs=7)
    assert r.epochs_run == 7 and r.best_epoch == 7 and all(np.isnan(h["check_pr_auc"]) for h in r.history)
    with pytest.raises(ValueError, match="epochs"):
        gnn.train(fit, cfg(), check_graph=check, epochs=7)
    with pytest.raises(ValueError, match="epochs"):
        gnn.train(fit, cfg())


def test_training_refuses_a_check_day_that_was_fitted():
    fit, check = fit_and_check()
    with pytest.raises(model.LeakageError):
        gnn.train(fit + [check], cfg(), check_graph=check)
    late = toy_day("2022-09-07", 4)  # a validation day can never be fitted
    with pytest.raises(model.LeakageError):
        gnn.train(fit + [late], cfg(), epochs=2)


def test_loss_weight_comes_from_the_fitting_seeds_only():
    fit, _ = fit_and_check()
    check = toy_day("2022-09-05", 3, positives=90)  # a different share of positives than the fitting days
    r = gnn.train(fit, cfg(full_max_epochs=3), check_graph=check)
    y = np.concatenate([g.y.numpy() for g in fit])
    assert r.pos_weight == pytest.approx((len(y) - y.sum()) / y.sum())


def test_shuffled_graphs_change_only_the_labels():
    fit, _ = fit_and_check()
    out = gnn.shuffled_graphs(fit, seed=0)
    assert sum(float(g.y.sum()) for g in out) == sum(float(g.y.sum()) for g in fit)
    assert any(not np.array_equal(a.y.numpy(), b.y.numpy()) for a, b in zip(fit, out))
    for a, b in zip(fit, out):
        assert a.data is b.data and np.array_equal(a.seed_index.numpy(), b.seed_index.numpy()) and a.day == b.day


def test_shuffled_labels_cannot_be_learned():
    """With the labels in random order the model can only guess (the D11 check, on the toy)."""
    fit, check = fit_and_check()
    c = cfg()
    r = gnn.train(gnn.shuffled_graphs(fit, seed=0), c, epochs=60)
    assert check_pr_auc(r.model, check, c) < 0.35  # the real rule gets above 0.9; guessing gets about 0.11


# ---------------------------------------------------------------- scoring

def test_sampled_scores_equal_full_batch_scores_when_the_budget_covers_every_transfer():
    fit, check = fit_and_check()
    c_full, c_samp = cfg(), cfg(path="sampled", fanout_per_step=50, batch_size=37)
    net = gnn.train(fit, c_full, epochs=10).model
    assert np.allclose(gnn.score(net, check, c_full), gnn.score(net, check, c_samp), atol=1e-5)


def test_sampled_scoring_is_repeatable():
    fit, check = fit_and_check()
    c = cfg(path="sampled", fanout_per_step=1)  # a budget of 1: sampling really drops transfers
    net = gnn.train(fit, c, epochs=3).model
    assert np.array_equal(gnn.score(net, check, c), gnn.score(net, check, c))


# ---------------------------------------------------------------- mixed precision and hubs (GPU only)

needs_cuda = pytest.mark.skipif(not HAS_TORCH or not __import__("torch").cuda.is_available(),
                                reason="needs a CUDA GPU") if HAS_TORCH else pytest.mark.skip(reason="no torch")


@needs_cuda
def test_a_huge_hub_stays_finite_in_mixed_precision():
    """60,000 payers into one hub, which pays one seed: sum aggregation in float16 overflowed on the
    real Sep 3 graph (Day 14 finding). The sums are kept in float32 and normalised before the MLP."""
    import torch

    payers = 60_000
    n = payers + 2
    hub, seed = payers, payers + 1
    x = np.ones((n, len(graph.NODE_INPUTS)), dtype=np.float32) * 30  # large inputs, as a summed hub gets
    src = np.append(np.arange(payers), hub)
    dst = np.append(np.full(payers, hub), seed)
    attr = np.ones((len(src), len(graph.EDGE_FEATURES)), dtype=np.float32) * 5
    start = graph.day_index("2022-09-05") * graph.DAY_MINUTES
    data = sampling.to_hetero({"x": x, "edge_index": np.stack([src, dst]), "edge_attr": attr,
                               "edge_time": np.full(len(src), start)})
    g = sampling.DayGraph(data, torch.tensor([seed]), torch.tensor([1.0]), pd.Timestamp("2022-09-05"), 3)
    for aggr in ("sum", "mean"):
        c = cfg(precision="amp", aggr=aggr, hidden=64, layers=2)
        net = gnn.build_model(c).to("cuda")
        assert np.isfinite(gnn.score(net, g, c, device="cuda")).all(), aggr
