"""Release 2 GNN (src/mulewatch/gnn_dev.py). Everything that needs torch is skipped in CI."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mulewatch import features, folds, gnn, gnn_dev, graph, trees
from test_gnn_torch import cfg, toy_day

ROOT = Path(__file__).resolve().parents[1]
torch_only = pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="torch not installed (CI)")
SETTING = dict(hidden=16, layers=2, aggr="mean", lr=1e-3, epochs=2, weight="sqrt")
N = 60


def fold(day="2022-09-05"):
    rng = np.random.default_rng(0)
    days = pd.date_range("2022-09-03", day)
    rows = pd.DataFrame([(n, d) for d in days for n in range(N)], columns=["node_id", "day"])
    rows[list(features.FEATURES)] = rng.random((len(rows), len(features.FEATURES)))
    truth = rows[["node_id", "day"]].assign(label=(rng.random(len(rows)) < 0.3).astype(int), is_hub=rows["node_id"] == 5)
    e = pd.DataFrame({"row_id": range(500), "src": rng.integers(0, N, 500), "dst": rng.integers(0, N, 500),
                      "t": rng.integers(0, (graph.day_index(day) + 1) * graph.DAY_MINUTES, 500), "usd": 10.0,
                      "payment_format": "ACH", "self_transfer": 0})
    return folds.Fold(pd.Timestamp(day), rows, truth, e[list(graph.EDGE_COLUMNS)], hubs={5})


def test_scaling_never_uses_the_check_day():
    f = fold()
    a = graph.fit_transforms(f.learn_rows(), last_day="2022-09-04")
    f.rows.loc[f.rows["day"] == f.day, features.FEATURES[0]] = 1e9
    assert a == graph.fit_transforms(f.learn_rows(), last_day="2022-09-04")
    with pytest.raises(ValueError):
        graph.fit_transforms(f.rows, last_day="2022-09-04")


def test_a_shuffled_run_above_a_line_stops_nothing_but_a_real_leak_does():
    base = 0.0037
    fine = gnn_dev.shuffled_verdict(0.5, [0.004] * 18 + [0.009, 0.008], base, 2.0)
    assert fine["passed"]  # single runs above 2 x guessing are inside the noise (release 1 stopped here)
    assert not gnn_dev.shuffled_verdict(0.5, [0.02] * 20, base, 2.0)["passed"]
    assert not gnn_dev.shuffled_verdict(0.01, [0.004] * 19 + [0.011], base, 2.0)["passed"]


@torch_only
def test_check_graph_has_no_labels_and_scores_every_active_account_hubs_too():
    f = fold()
    fit, check = gnn_dev.graphs(f, N)
    assert [str(g.day.date()) for g in fit] == ["2022-09-03", "2022-09-04"] and check.y is None
    assert 5 in check.seed_index.tolist() and all(5 not in g.seed_index.tolist() for g in fit)
    c = gnn_dev.config(gnn.load_config(ROOT / "configs" / "gnn.toml"), SETTING, seed=0)
    r = gnn_dev.fit(fit, c, 2, "sqrt", before=f.day, device="cpu")
    s = gnn_dev.score(r.model, check, c, device="cpu")
    assert len(s) == N and np.isfinite(s["score"]).all() and r.epochs_run == 2


@torch_only
def test_check_day_labels_change_no_score():
    a, b = fold(), fold()
    b.truth.loc[b.truth["day"] == b.day, "label"] = 1
    c = gnn_dev.config(gnn.load_config(ROOT / "configs" / "gnn.toml"), SETTING, seed=0)
    out = []
    for f in (a, b):
        fit, check = gnn_dev.graphs(f, N)
        out.append(gnn_dev.score(gnn_dev.fit(fit, c, 1, "full", before=f.day, device="cpu").model, check, c, device="cpu")["score"])
    assert (out[0] == out[1]).all()


@torch_only
def test_a_check_day_graph_is_refused_as_a_learning_day():
    with pytest.raises(trees.NotAllowed):
        gnn_dev.fit([toy_day("2022-09-05", 0)], cfg(), 1, "sqrt", before="2022-09-05", device="cpu")


@torch_only
def test_the_last_layer_is_32_bit_and_the_network_is_otherwise_the_same():
    import torch

    g, c = toy_day("2022-09-04", 0), cfg()
    old, new = gnn.build_model(c), gnn_dev.build_model(c)
    assert all(torch.equal(a, b) for a, b in zip(old.state_dict().values(), new.state_dict().values()))
    batch = next(iter(gnn._batches(g, c, seed=0, shuffle=False)))
    with torch.no_grad():
        assert torch.equal(old(batch), new(batch))  # in 32-bit throughout they agree
        with torch.autocast("cpu", dtype=torch.bfloat16):
            a, b = old(batch), new(batch)
    rounded = lambda s: torch.equal(s, s.to(torch.bfloat16).float())
    assert rounded(a) and not rounded(b)


@torch_only
def test_graphs_from_disk_give_the_same_batches_and_the_same_model_as_release_1_training(tmp_path):
    import torch
    from mulewatch import sampling

    fit = [toy_day("2022-09-03", 1), toy_day("2022-09-04", 2)]
    disk = gnn_dev.DiskGraphs(tmp_path, [g.day for g in fit])
    for g in fit:
        disk.save(g)
    c = cfg(path="sampled")
    for a, b in zip(fit, disk):
        one, two = ([sampling.batch_fingerprint(x) for x in gnn._batches(g, c, seed=5, shuffle=True)] for g in (a, b))
        assert one == two and len(one) > 1
    want = gnn_dev.fit(fit, c, 3, "sqrt", before="2022-09-05", device="cpu").model.state_dict()
    weight = trees.positive_weight(pd.concat([gnn.seed_frame(g) for g in fit])["label"], "sqrt")
    seen = {}
    gnn_dev.fit_epochs(disk, disk.days, c, 3, weight, "2022-09-05", lambda net, e: seen.update({e: {k: v.clone() for k, v in net.state_dict().items()}}), device="cpu")
    assert list(seen) == [1, 2, 3] and all(torch.equal(want[k], seen[3][k]) for k in want)


@torch_only
@pytest.mark.parametrize("smooth", [False, True])
def test_a_stopped_run_continues_to_the_same_model(tmp_path, smooth):
    import torch

    fit = [toy_day("2022-09-03", 1), toy_day("2022-09-04", 2)]
    days, c, out = [g.day for g in fit], cfg(path="sampled"), []

    class Stop(Exception):
        pass

    def stop_after_two(net, epoch):
        if epoch == 3:
            raise Stop
    run = lambda path, after: gnn_dev.fit_epochs(fit, days, c, 4, 3.0, "2022-09-05", after, device="cpu", smooth=smooth, state_path=path)
    keep = lambda net, e: out.append({k: v.clone() for k, v in net.state_dict().items()}) if e == 4 else None
    run(None, keep)
    with pytest.raises(Stop):
        run(tmp_path / "s.pt", stop_after_two)
    run(tmp_path / "s.pt", keep)
    assert all(torch.equal(out[0][k], out[1][k]) for k in out[0])


@torch_only
def test_a_run_stopped_after_its_last_epoch_gives_back_its_model(tmp_path):
    """Stopped after the last state was saved but before scoring: no epoch is left to run, so the model must come
    from the saved state, and it must be the same model."""
    import torch

    fit = [toy_day("2022-09-03", 1), toy_day("2022-09-04", 2)]
    days, c, kept = [g.day for g in fit], cfg(path="sampled"), {}
    gnn_dev.fit_epochs(fit, days, c, 2, 3.0, "2022-09-05", lambda net, e: kept.update(net=net), device="cpu", state_path=tmp_path / "s.pt")
    again = {}
    gnn_dev.fit_epochs(fit, days, c, 2, 3.0, "2022-09-05", lambda net, e: again.update(net=net), device="cpu", state_path=tmp_path / "s.pt")
    assert again == {}
    got = gnn_dev.net_from_state(tmp_path / "s.pt", c, device="cpu")
    want = kept["net"].state_dict()
    assert not got.training and all(torch.equal(want[k], got.state_dict()[k]) for k in want)


@torch_only
def test_fit_epochs_refuses_a_check_day():
    with pytest.raises(trees.NotAllowed):
        gnn_dev.fit_epochs([toy_day("2022-09-05", 1)], ["2022-09-05"], cfg(), 1, 1.0, "2022-09-05", lambda *a: None, device="cpu")


@torch_only
def test_the_first_learning_day_is_september_3_unless_the_dataset_starts_earlier():
    """HI-Large begins on Aug 1, so its models may learn from Aug 8 on. The old rule stays for everything else."""
    run = lambda day, **k: gnn_dev.fit_epochs([toy_day(day, 1)], [day], cfg(path="sampled"), 1, 1.0, "2022-09-05", lambda *a: None, device="cpu", **k)
    for day, k in (("2022-09-02", {}), ("2022-08-20", {}), ("2022-08-07", {"first": "2022-08-08"})):
        with pytest.raises(trees.NotAllowed):
            run(day, **k)
    assert len(run("2022-08-20", first="2022-08-08")) == 1


@torch_only
def test_an_august_graph_equals_the_same_graph_in_september():
    """Minutes count from Sep 1, so August is negative. Nothing the model sees may change because of that."""
    f, shift = fold(), pd.Timedelta(days=21)
    rows, e = f.rows[f.rows["day"] == f.day], f.edges
    scaling = graph.fit_transforms(f.learn_rows(), last_day=f.day - pd.Timedelta(days=1))
    early = lambda t: t.assign(day=t["day"] - shift)
    a = graph.day_arrays(e, rows, scaling, f.day, rows[["node_id", "day"]], n_nodes=N)
    b = graph.day_arrays(e.assign(t=e["t"] - 21 * graph.DAY_MINUTES), early(rows), scaling, f.day - shift, early(rows[["node_id", "day"]]), n_nodes=N)
    assert len(a["edge_time"]) > 50 and (b["edge_time"] < 0).all()
    for k in ("x", "edge_index", "edge_attr", "seed_index"):
        assert np.array_equal(a[k], b[k]), k


def test_scaling_read_one_column_at_a_time_is_the_same_scaling():
    learn = fold("2022-09-07").learn_rows().reset_index(drop=True)
    learn.loc[::7, graph.EMPTY_COLUMNS[0]] = np.nan
    learn[features.FEATURES[1]] = 3.0  # a constant column: spread 0 becomes 1
    want = graph.fit_transforms(learn, last_day="2022-09-06")
    got = gnn_dev.scaling_by_column(lambda c: learn[c])
    for k in ("mean", "std"):
        assert got[k] == pytest.approx(want[k], rel=1e-12, abs=1e-15)
    assert got["rows"] == want["rows"] and set(got) == set(want)


def test_ahead_keeps_the_order_passes_errors_on_and_lets_go_when_stopped():
    import threading

    assert list(gnn_dev.ahead(iter(range(50)), 3)) == list(range(50))

    def broken():
        yield 1
        raise ValueError("inside")
    with pytest.raises(ValueError, match="inside"):
        list(gnn_dev.ahead(broken(), 3))
    before = threading.active_count()
    g = gnn_dev.ahead(iter(range(10_000)), 2)
    assert next(g) == 0
    g.close()
    assert threading.active_count() == before


def test_one_helper_thread_makes_every_batch_and_keeps_nothing():
    """A new thread for every day left 13 processor-pool threads behind each time: 45 became 469 after 30 days (docs/gnn_memory_growth.md)."""
    import threading
    import weakref

    class Day:
        pass

    def makes(day):
        yield threading.get_ident()
        yield threading.get_ident()

    seen, days = set(), []
    for _ in range(5):
        day = Day()
        days.append(weakref.ref(day))
        seen |= set(gnn_dev.ahead(makes(day), 2))
        del day
    assert len(seen) == 1 and seen != {threading.get_ident()}
    assert [d() for d in days] == [None] * 5
    first, second = gnn_dev.ahead(iter(range(100)), 2), gnn_dev.ahead(iter(range(100, 200)), 2)  # two at once must not wait for each other
    assert list(zip(first, second)) == list(zip(range(100), range(100, 200)))


@torch_only
def test_a_day_can_be_let_go(tmp_path):
    import weakref

    day = toy_day("2022-09-03", 1)
    disk = gnn_dev.DiskGraphs(tmp_path, ["2022-09-03"])
    disk.save(day)
    held = weakref.ref(disk[0].data)
    assert held() is not None
    disk.let_go()
    assert held() is None and len(disk[0].seed_index) == len(day.seed_index)


@torch_only
def test_batches_made_ahead_give_the_same_batches_and_model(tmp_path):
    import torch
    from mulewatch import sampling

    fit, c, out = [toy_day("2022-09-03", 1), toy_day("2022-09-04", 2)], cfg(path="sampled"), []
    prints = [[sampling.batch_fingerprint(b) for b in make(gnn._batches(fit[0], c, seed=5, shuffle=True))]
              for make in (list, lambda g: gnn_dev.ahead(g, 4))]
    assert prints[0] == prints[1] and len(prints[0]) > 1
    for held in (0, 4):
        gnn_dev.fit_epochs(fit, [g.day for g in fit], c, 3, 3.0, "2022-09-05",
                           lambda net, e: out.append({k: v.clone() for k, v in net.state_dict().items()}) if e == 3 else None, device="cpu", ahead_by=held)
    assert all(torch.equal(out[0][k], out[1][k]) for k in out[0])


@torch_only
def test_a_check_day_on_disk_carries_no_labels(tmp_path):
    f = fold()
    _, check = gnn_dev.graphs(f, N)
    disk = gnn_dev.DiskGraphs(tmp_path, [f.day])
    disk.save(check)
    assert disk[0].y is None and disk[0].seed_index.tolist() == check.seed_index.tolist()


def test_a_bank_first_seen_after_the_counting_days_gets_the_average_only_when_allowed():
    """HI-Medium Sep 8: a new bank has no size bin. Same inputs as before, no new column, and any other gap still stops."""
    f = fold()
    t = graph.fit_transforms(f.learn_rows(), last_day="2022-09-04")
    day = f.rows[f.rows["day"] == f.day].reset_index(drop=True)
    full = graph.node_matrix(day, t, N)
    day.loc[3, "bank_size_bin"] = np.nan
    with pytest.raises(ValueError, match="bank_size_bin"):
        graph.node_matrix(day, t, N)
    x = graph.node_matrix(day, t, N, may_be_empty=("bank_size_bin",))
    c, n = graph.NODE_INPUTS.index("bank_size_bin"), day.loc[3, "node_id"]
    assert x.shape == full.shape and x[n, c] == 0.0
    x[n, c] = full[n, c]
    assert (x == full).all()
    day.loc[4, "out_count"] = np.nan
    with pytest.raises(ValueError, match="out_count"):
        graph.node_matrix(day, t, N, may_be_empty=("bank_size_bin",))


@torch_only
def test_the_day_before_is_gone_from_memory_when_the_next_one_is_loaded(tmp_path):
    """The batch maker leaves reference loops around a day graph, which only the garbage collector frees. Waiting
    for it let old HI-Medium days pile up (4 to 17 GB, 2026-12-23)."""
    import gc
    import weakref

    disk = gnn_dev.DiskGraphs(tmp_path, ["2022-09-03", "2022-09-04"])
    for g in (toy_day("2022-09-03", 1), toy_day("2022-09-04", 2)):
        disk.save(g)
    gc.disable()
    try:
        g = disk[0]
        loop = [g]
        loop.append(loop)  # what the batch maker does: a loop that holds the day
        old = weakref.ref(g.data)
        g = loop = None
        assert old() is not None
        disk[1]
        assert old() is None
    finally:
        gc.enable()
