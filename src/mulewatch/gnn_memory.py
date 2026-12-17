"""Rough GPU memory arithmetic for a full-batch GNN (Day 11).

This is an ESTIMATE, not a measurement: it can be off by about 2x. It counts
the inputs plus the tensors a GIN-style layer with edge features keeps for the
backward pass. Model weights and optimiser state are small and left out.
Measured peaks are in docs/gnn_memory.md.
"""

# Graph sizes from docs/day1_validation.md and docs/split_definition.md.
NODES = 515_088  # distinct (bank, account) pairs
EDGES = {"sep1-6": 3_248_921, "sep1-8": 4_214_445, "sep1-10": 5_077_237}

BYTES = {"fp32": 4, "amp": 2}  # amp: activations in 16-bit floats


def estimate(
    nodes: int,
    edges: int,
    hidden: int,
    layers: int,
    directions: int = 1,
    precision: str = "fp32",
    node_features: int = 40,
    edge_features: int = 16,
    edge_tensors_per_layer: int = 3,
    node_tensors_per_layer: int = 3,
) -> dict:
    """Bytes needed, split into inputs, edge activations and node activations."""
    if precision not in BYTES:
        raise ValueError(f"precision must be one of {sorted(BYTES)}, got {precision!r}")
    b = BYTES[precision]
    inputs = 2 * edges * 8 + edges * edge_features * 4 + nodes * node_features * 4
    edge_act = layers * directions * edge_tensors_per_layer * edges * hidden * b
    node_act = layers * node_tensors_per_layer * nodes * hidden * b
    return {
        "inputs": inputs,
        "edge_activations": edge_act,
        "node_activations": node_act,
        "total": inputs + edge_act + node_act,
    }
