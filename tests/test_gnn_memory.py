"""The GNN memory calculator, checked against sums worked out by hand."""

import pytest

from mulewatch import gnn_memory as gm


def test_small_graph_worked_by_hand():
    # 10 nodes, 100 edges, width 8, 2 layers, one direction, fp32 (4 bytes).
    # inputs: edge_index 2*100*8 = 1,600; edge features 100*16*4 = 6,400;
    #         node features 10*40*4 = 1,600 -> 9,600
    # edge activations: 2 layers * 1 direction * 3 tensors * 100 * 8 * 4 = 19,200
    # node activations: 2 layers * 3 tensors * 10 * 8 * 4 = 1,920
    est = gm.estimate(nodes=10, edges=100, hidden=8, layers=2)
    assert est["inputs"] == 9_600
    assert est["edge_activations"] == 19_200
    assert est["node_activations"] == 1_920
    assert est["total"] == 30_720


def test_both_directions_double_edge_activations_only():
    one = gm.estimate(nodes=10, edges=100, hidden=8, layers=2, directions=1)
    two = gm.estimate(nodes=10, edges=100, hidden=8, layers=2, directions=2)
    assert two["edge_activations"] == 2 * one["edge_activations"]
    assert two["inputs"] == one["inputs"]
    assert two["node_activations"] == one["node_activations"]


def test_mixed_precision_halves_activations_not_inputs():
    full = gm.estimate(nodes=10, edges=100, hidden=8, layers=2, precision="fp32")
    half = gm.estimate(nodes=10, edges=100, hidden=8, layers=2, precision="amp")
    assert half["edge_activations"] * 2 == full["edge_activations"]
    assert half["node_activations"] * 2 == full["node_activations"]
    assert half["inputs"] == full["inputs"]


def test_learning_graph_matches_plan_table():
    # Plan: Sep 1-6 graph, H=64, 2 layers, both directions, fp32 -> about 10 GB of edge activations.
    est = gm.estimate(nodes=515_088, edges=3_248_921, hidden=64, layers=2, directions=2)
    assert est["edge_activations"] == 2 * 2 * 3 * 3_248_921 * 64 * 4
    assert 9.9e9 < est["edge_activations"] < 10.0e9


def test_graph_sizes_are_the_documented_counts():
    # docs/split_definition.md and docs/day1_validation.md
    assert gm.NODES == 515_088
    assert gm.EDGES == {"sep1-6": 3_248_921, "sep1-8": 4_214_445, "sep1-10": 5_077_237}


def test_unknown_precision_refused():
    with pytest.raises(ValueError):
        gm.estimate(nodes=10, edges=100, hidden=8, layers=2, precision="int8")
