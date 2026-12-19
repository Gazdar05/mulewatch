"""Day 13: neighbour sampling and the full-batch path (src/mulewatch/sampling.py). Leakage tests S1-S10.

Toy data from tests/test_graph.py (transfers at 23:59, 00:00 and 00:01 around midnight), plus a
"star" toy where a hub receives from 30 accounts, to test the neighbour budget (the hub cap, 4a).
Each test was proved by a planted bug that made it fail (docs/sampling_definition.md).
Tests that need torch are skipped where it is not installed (CI).
"""

import importlib.util

import numpy as np
import pandas as pd
import pytest

from mulewatch import graph, sampling, splits
from test_graph import D5, N, RATES, minute, toy_edges, toy_rows, toy_transforms

HAS_TORCH = importlib.util.find_spec("torch") is not None
needs_torch = pytest.mark.skipif(not HAS_TORCH, reason="torch not installed (CI)")
HUB = 5
STAR_N = 40


def day_graph(edges=None, rows=None, seeds=None, day=D5, n_nodes=N, hubs=(HUB,)):
    edges = toy_edges() if edges is None else edges
    rows = toy_rows(day) if rows is None else rows
    seeds = pd.DataFrame({"node_id": [1, 3], "day": pd.Timestamp(day), "label": [0, 1]}) if seeds is None else seeds
    return sampling.day_graph(edges, rows, toy_transforms(), day, seeds, n_nodes=n_nodes, hubs=hubs)


def future_edges():
    """Transfers at 00:00 and 00:01 on Sep 6, and a much later one: all after the end of Sep 5."""
    return pd.DataFrame({"row_id": [7, 8, 9], "src": [0, 1, 3], "dst": [3, 3, 1],
                         "t": [minute(6, 0, 0), minute(6, 0, 1), minute(9, 12, 0)], "usd": [1e6, 7.0, 3.0],
                         "payment_format": ["ACH", "Wire", "Cash"], "self_transfer": [0, 0, 0]})


def with_future():
    return day_graph(edges=pd.concat([toy_edges(), future_edges()], ignore_index=True),
                     rows=pd.concat([toy_rows(), toy_rows("2022-09-06", value=99.0)], ignore_index=True))


def star_edges():
    """Seed 1 pays hub 5 on Sep 5; 30 accounts (10..39) pay the hub on Sep 4."""
    src = [1] + list(range(10, 40))
    return pd.DataFrame({"row_id": range(1, 32), "src": src, "dst": [HUB] * 31,
                         "t": [minute(5, 10, 0)] + [minute(4, 9, i) for i in range(30)], "usd": 10.0,
                         "payment_format": "ACH", "self_transfer": 0})


def star_graph():
    seeds = pd.DataFrame({"node_id": [1], "day": pd.Timestamp(D5), "label": [1]})
    return day_graph(edges=star_edges(), seeds=seeds, n_nodes=STAR_N)


def sampled(g, fanout=(-1, -1), batch_size=8, seed=0):
    return list(sampling.sampled_batches(g, fanout=fanout, batch_size=batch_size, seed=seed))


def both_paths(g):
    return {"full": [sampling.full_batch(g)], "sampled": sampled(g)}


def edge_times(batch):
    return np.concatenate([batch.data[et].edge_time.numpy() for et in sampling.EDGE_TYPES])


def seed_outputs(g, path):
    model = sampling.probe_model(seed=0)
    out = {}
    for b in both_paths(g)[path]:
        for node, value in zip(b.seed_nodes.tolist(), model(b).detach().numpy()):
            out[node] = value
    return out


# ---------------------------------------------------------------- S1: the cut-off, both paths

@needs_torch
@pytest.mark.parametrize("path", ["full", "sampled"])
def test_s1_every_edge_inside_the_window(path):
    start, end = sampling.window_bounds(D5)
    assert (start, end) == (minute(3, 0, 0), minute(6, 0, 0))
    for b in both_paths(with_future())[path]:
        t = edge_times(b)
        assert len(t) and t.min() >= start and t.max() < end


@needs_torch
@pytest.mark.parametrize("path", ["full", "sampled"])
def test_s1_guard_stops_an_edge_at_midnight_of_d_plus_1(path):
    g = day_graph()
    sends = g.data[sampling.SENDS]
    sends.edge_time[-1] = minute(6, 0, 0)  # smuggle 00:00 on Sep 6 into the graph
    with pytest.raises(sampling.LeakError):
        sampled(g) if path == "sampled" else sampling.full_batch(g)
    sends.edge_time[-1] = minute(5, 23, 59)
    sampling.full_batch(g)  # 23:59 on D is allowed


@needs_torch
def test_s1_guard_stops_an_edge_before_the_window():
    g = day_graph()
    g.data[sampling.REV].edge_time[0] = minute(2, 23, 59)
    with pytest.raises(sampling.LeakError):
        sampling.full_batch(g)


# ---------------------------------------------------------------- S2: adding the future changes nothing

@needs_torch
@pytest.mark.parametrize("path", ["full", "sampled"])
def test_s2_future_transfers_and_rows_change_no_batch(path):
    a, b = both_paths(day_graph())[path], both_paths(with_future())[path]
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert sampling.batch_fingerprint(x) == sampling.batch_fingerprint(y)


# ---------------------------------------------------------------- S3: message passing ignores the future

@needs_torch
@pytest.mark.parametrize("path", ["full", "sampled"])
def test_s3_gnn_outputs_ignore_the_future(path):
    base, changed = seed_outputs(day_graph(), path), seed_outputs(with_future(), path)
    assert base.keys() == changed.keys() == {1, 3}
    for node in base:
        assert np.array_equal(base[node], changed[node])


# ---------------------------------------------------------------- S4: all neighbours = the whole graph

@needs_torch
@pytest.mark.parametrize("make", [day_graph, star_graph])
def test_s4_sampling_every_neighbour_equals_the_whole_graph(make):
    g = make()
    full, samp = seed_outputs(g, "full"), seed_outputs(g, "sampled")
    assert full.keys() == samp.keys()
    for node in full:
        assert np.allclose(full[node], samp[node], rtol=1e-5, atol=1e-6), node


# ---------------------------------------------------------------- S5: both directions (sampler)

@needs_torch
def test_s5_a_seed_that_only_pays_still_hears_from_its_receiver():
    g = day_graph()
    # In the Sep 5 window account 1 only sends (1 -> 2 on Sep 3), so 'sends' brings it nothing;
    # 'rev_sends' must bring the message from 2 back to 1.
    for b in sampled(g, fanout=(-1,)):
        n_id = b.data[sampling.NODE].n_id
        rev = b.data[sampling.REV].edge_index
        pairs = {(int(n_id[s]), int(n_id[d])) for s, d in rev.t().tolist()}
        assert (2, 1) in pairs
    full = sampling.full_batch(g).data
    assert full[sampling.REV].edge_index.tolist() == full[sampling.SENDS].edge_index.flip(0).tolist()


# ---------------------------------------------------------------- S6: labels never inputs

@needs_torch
@pytest.mark.parametrize("path", ["full", "sampled"])
def test_s6_labels_and_laundering_flag_never_inputs(path):
    flipped = day_graph(edges=toy_edges(flip=True),
                        seeds=pd.DataFrame({"node_id": [1, 3], "day": pd.Timestamp(D5), "label": [1, 0]}))
    a, b = both_paths(day_graph())[path], both_paths(flipped)[path]
    for x, y in zip(a, b):
        assert sampling.batch_fingerprint(x) == sampling.batch_fingerprint(y)
        for store in x.data.stores:
            assert "y" not in store and "label" not in store
    ya = {n: v for x in a for n, v in zip(x.seed_nodes.tolist(), x.y.tolist())}
    yb = {n: v for x in b for n, v in zip(x.seed_nodes.tolist(), x.y.tolist())}
    assert ya == {1: 0.0, 3: 1.0} and yb == {1: 1.0, 3: 0.0}


# ---------------------------------------------------------------- S7: seeds only, never hubs

@needs_torch
@pytest.mark.parametrize("path", ["full", "sampled"])
def test_s7_loss_rows_are_the_seeds_only(path):
    g = star_graph()
    for b in both_paths(g)[path]:
        assert len(b.seed_pos) == len(b.y) == len(b.seed_nodes)
        node_ids = b.data[sampling.NODE].n_id if path == "sampled" else np.arange(STAR_N)
        assert [int(node_ids[p]) for p in b.seed_pos] == b.seed_nodes.tolist() == [1]
    assert len(sampling.probe_model(seed=0)(both_paths(g)[path][0])) == 1


def test_s7_hub_seed_refused():
    seeds = pd.DataFrame({"node_id": [1, HUB], "day": pd.Timestamp(D5), "label": [0, 1]})
    with pytest.raises(ValueError, match="hub"):
        day_graph(seeds=seeds)


# ---------------------------------------------------------------- S8: the neighbour budget is the hub cap (4a)

@needs_torch
@pytest.mark.parametrize("k", [1, 3, 7])
def test_s8_no_node_hears_from_more_than_its_budget(k):
    for b in sampled(star_graph(), fanout=(k, k)):
        for et in sampling.EDGE_TYPES:
            dst = b.data[et].edge_index[1].numpy()
            assert len(dst) == 0 or np.bincount(dst).max() <= k
        hub_pos = int((b.data[sampling.NODE].n_id == HUB).nonzero()[0, 0])
        assert int((b.data[sampling.SENDS].edge_index[1] == hub_pos).sum()) == k  # hub hears k of its 30


@needs_torch
def test_s8_full_batch_hub_hears_every_message():
    """Stated, not capped: in the full-batch path the hub receives all 31 transfers."""
    data = sampling.full_batch(star_graph()).data
    assert int((data[sampling.SENDS].edge_index[1] == HUB).sum()) == 31


# ---------------------------------------------------------------- S9: reproducible sampling

@needs_torch
def test_s9_same_seed_same_batches():
    g = star_graph()
    a = [sampling.batch_fingerprint(b) for b in sampled(g, fanout=(3, 3), seed=7)]
    b = [sampling.batch_fingerprint(b) for b in sampled(g, fanout=(3, 3), seed=7)]
    c = [sampling.batch_fingerprint(b) for b in sampled(g, fanout=(3, 3), seed=8)]
    assert a == b
    assert a != c  # 3 of 30: a different seed picks differently


# ---------------------------------------------------------------- S10: locked parts

def test_s10_locked_parts_refused_before_anything_is_read():
    for part in splits.LOCKED_PARTS:
        with pytest.raises(splits.TestLocked):
            sampling.part_edges(None, part, RATES)


# ---------------------------------------------------------------- coverage of a neighbour budget (5a)

def test_coverage_by_hand():
    # account 0 receives 3 transfers, account 1 receives 1, account 2 sends 4 (one direction each)
    edge_index = np.array([[2, 2, 2, 2], [0, 0, 0, 1]])
    rows = sampling.coverage(edge_index, n_nodes=3, budgets=(1, 3))
    got = {(r["direction"], r["budget"]): r for r in rows}
    hears = got[("hears_from_payers", 1)]
    assert hears["accounts"] == 2 and hears["accounts_complete"] == 1 and hears["transfers_kept"] == 2
    assert got[("hears_from_payers", 3)]["accounts_complete"] == 2
    payees = got[("hears_from_payees", 3)]
    assert payees["accounts"] == 1 and payees["accounts_complete"] == 0 and payees["transfers_kept"] == 3
    assert all(r["transfers"] == 4 for r in rows)


def test_coverage_can_leave_accounts_out():
    edge_index = np.array([[2, 2, 2, 2], [0, 0, 0, 1]])
    rows = sampling.coverage(edge_index, n_nodes=3, budgets=(1,), leave_out=[0])
    hears = [r for r in rows if r["direction"] == "hears_from_payers"][0]
    assert hears["accounts"] == 1 and hears["transfers"] == 1


def test_neighbour_budget_constant_matches_the_committed_file():
    import json
    from pathlib import Path

    f = json.loads((Path(__file__).resolve().parents[1] / "docs" / "gnn_neighbour_budget.json").read_text(encoding="utf-8"))
    assert tuple(f["neighbour_budget"]["per_direction_per_step"]) == sampling.NEIGHBOUR_BUDGET == (25, 25)
    assert f["fixed_before_any_gnn_validation_try"] is True and f["gnn_validation_tries_used_when_fixed"] == 0
