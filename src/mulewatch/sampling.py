"""Day 13: neighbour sampling and the full-batch path for the GNN. Rules: docs/sampling_definition.md.

Approved by Zayyan on 2026-12-19 as 1a, 2a, 3b, 4a, 5a, 6a:
- 1a: sampling happens only inside the day-D graph of Day 12, which holds no transfer after the end
  of D; every batch (and the full graph) is checked again: each edge time must lie in
  [00:00 on D-2, 00:00 on D+1), otherwise LeakError. PyG's own time-aware sampling is NOT used.
- 2a: "at or before the cut-off" means at or before the end of day D (the tree's rule).
- 3b: two edge types. 'sends' (payer -> payee): an account hears from the accounts that paid it.
  'rev_sends' (the same transfers flipped): an account hears from the accounts it paid. Each type
  has its own neighbour budget. The direction is a type, never an input column.
- 4a: the neighbour budget is the hub cap: in a sampled batch no account hears from more than k
  transfers per direction per step. No transfer is deleted. In the full-batch path a hub hears from
  every transfer (stated, not capped).
- Labels never live inside the graph: they sit next to it and are looked up for each batch's seeds.

Two paths, kept side by side (Days 14-15 choose the main one): full_batch() and sampled_batches().
probe_model() is a GNN with random weights for the leakage tests and the measurements only; it is
not the Day 14 model. Needs the `gnn` extra, except coverage() and part_edges().
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from mulewatch import graph, splits

NODE = "account"
SENDS = (NODE, "sends", NODE)
REV = (NODE, "rev_sends", NODE)
EDGE_TYPES = (SENDS, REV)
DIRECTION_NAMES = {SENDS: "hears_from_payers", REV: "hears_from_payees"}
BUDGETS = (5, 10, 15, 25)  # measured on TRAIN windows (5a); the default is chosen from them
NEIGHBOUR_BUDGET = (25, 25)  # fixed 2026-12-19 in docs/gnn_neighbour_budget.json, before any GNN validation try


class LeakError(RuntimeError):
    """An edge outside the scored day's window reached the GNN."""


def window_bounds(day, window: int = graph.WINDOW) -> tuple[int, int]:
    """[start, end) in minutes since Sep 1: 00:00 on D-(window-1) to 00:00 on D+1 (not included)."""
    k = graph.day_index(day)
    return (k - window + 1) * graph.DAY_MINUTES, (k + 1) * graph.DAY_MINUTES


def part_edges(con, part: str, rates: dict[str, float], unlock_reason: str | None = None, **load):
    """Edges of one split part for sampling. Test and stress refuse before anything is read."""
    if part in splits.LOCKED_PARTS and not (unlock_reason and unlock_reason.strip()):
        raise splits.TestLocked(f"{part!r} is sampled only on Day 18, with a logged unlock reason")
    return graph.part_edges(con, part, rates, unlock_reason=unlock_reason, **load)


# ---------------------------------------------------------------- the day graph

@dataclass
class DayGraph:
    data: object  # torch_geometric HeteroData: x, two edge types; no label anywhere
    seed_index: object  # torch int64, node ids of the seeds
    y: object  # torch float32 labels of the seeds (same order), or None when scoring
    day: pd.Timestamp
    window: int


@dataclass
class Batch:
    data: object  # HeteroData: the whole day graph (full batch) or a sampled subgraph
    seed_pos: object  # rows of data[NODE] that are seeds: the only rows a loss or score uses
    seed_nodes: object  # their node ids
    y: object  # their labels, or None


def check_seeds(seed_index, hubs) -> None:
    hit = sorted(set(np.asarray(seed_index).tolist()) & set(hubs))
    if hit:
        raise ValueError(f"hub accounts {hit} can never be seeds (Day 12, 5a)")


def check_times(data, day, window: int) -> None:
    """Every edge time of every type inside [start of D-(window-1), start of D+1)."""
    start, end = window_bounds(day, window)
    for et in EDGE_TYPES:
        t = data[et].edge_time
        if len(t) and (int(t.min()) < start or int(t.max()) >= end):
            raise LeakError(f"{et[1]} edge times {int(t.min())}..{int(t.max())} leave the window "
                            f"[{start}, {end}) of {pd.Timestamp(day).date()}")


def to_hetero(arrays: dict):
    """Day 12 arrays -> HeteroData with 'sends' and 'rev_sends'. Labels are not copied in."""
    import torch
    from torch_geometric.data import HeteroData

    ei = torch.from_numpy(np.array(arrays["edge_index"], dtype=np.int64))
    ea = torch.from_numpy(np.array(arrays["edge_attr"], dtype=np.float32))
    et = torch.from_numpy(np.array(arrays["edge_time"], dtype=np.int64))
    data = HeteroData()
    data[NODE].x = torch.from_numpy(np.array(arrays["x"], dtype=np.float32))
    data[SENDS].edge_index, data[SENDS].edge_attr, data[SENDS].edge_time = ei, ea, et
    data[REV].edge_index, data[REV].edge_attr, data[REV].edge_time = ei.flip(0), ea.clone(), et.clone()
    return data


def day_graph(edges: pd.DataFrame, rows: pd.DataFrame, transforms: dict, day, seeds: pd.DataFrame,
              n_nodes: int, window: int = graph.WINDOW, hubs=(), may_be_empty=()) -> DayGraph:
    """The two-way graph of day D (built by graph.day_arrays), checked for time and hub seeds."""
    arrays = graph.day_arrays(edges, rows, transforms, day, seeds, n_nodes=n_nodes, window=window, may_be_empty=may_be_empty)
    check_seeds(arrays["seed_index"], hubs)  # before torch is needed
    import torch

    data = to_hetero(arrays)
    check_times(data, day, window)
    y = None if arrays["y"] is None else torch.from_numpy(np.array(arrays["y"], dtype=np.float32))
    return DayGraph(data, torch.from_numpy(np.array(arrays["seed_index"])), y, pd.Timestamp(day), window)


# ---------------------------------------------------------------- the two paths

def full_batch(g: DayGraph) -> Batch:
    """The whole day graph as one batch. Hubs hear from every transfer (no cap)."""
    check_times(g.data, g.day, g.window)
    return Batch(g.data, g.seed_index, g.seed_index, g.y)


def sampled_batches(g: DayGraph, fanout, batch_size: int, seed: int = 0, shuffle: bool = True):
    """Mini-batches of seeds with their sampled neighbourhoods.

    fanout: transfers heard per account, per direction, per step (-1 = all), e.g. (10, 10).
    The same seed gives the same batches (S9).
    """
    import torch
    from torch_geometric.loader import NeighborLoader

    check_times(g.data, g.day, g.window)
    torch.manual_seed(seed)
    loader = NeighborLoader(g.data, num_neighbors={et: list(fanout) for et in EDGE_TYPES},
                            input_nodes=(NODE, g.seed_index), batch_size=batch_size, shuffle=shuffle)
    for b in loader:
        check_times(b, g.day, g.window)
        store = b[NODE]
        pos = torch.arange(store.batch_size)
        nodes = store.n_id[: store.batch_size]
        if not torch.equal(nodes, g.seed_index[store.input_id]):
            raise RuntimeError("the first rows of a batch are not its seeds")
        yield Batch(b, pos, nodes, None if g.y is None else g.y[store.input_id])


def batch_fingerprint(b: Batch) -> str:
    """Hash of what the GNN sees in a batch: node ids, x, edges (as node ids), edge inputs, times."""
    import torch

    data = b.data
    n_id = data[NODE].n_id if "n_id" in data[NODE] else torch.arange(data[NODE].num_nodes)
    h = hashlib.sha256()
    for part in (n_id, data[NODE].x, b.seed_nodes):
        h.update(part.numpy().tobytes())
    for et in EDGE_TYPES:
        s = data[et]
        h.update(n_id[s.edge_index].numpy().tobytes())
        h.update(s.edge_attr.numpy().tobytes())
        h.update(s.edge_time.numpy().tobytes())
    return h.hexdigest()


def probe_model(seed: int = 0, hidden: int = 64, layers: int = 2):
    """Random-weight GNN (GINE layers, one per direction, summed). For tests and measurements only."""
    import torch
    from torch_geometric.nn import GINEConv, HeteroConv

    torch.manual_seed(seed)

    def mlp():
        return torch.nn.Sequential(torch.nn.Linear(hidden, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, hidden))

    class Probe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = torch.nn.Linear(len(graph.NODE_INPUTS), hidden)
            self.convs = torch.nn.ModuleList(
                HeteroConv({et: GINEConv(mlp(), edge_dim=len(graph.EDGE_FEATURES)) for et in EDGE_TYPES}, aggr="sum")
                for _ in range(layers))
            self.out = torch.nn.Linear(hidden, 1)

        def forward(self, b: Batch):
            x = {NODE: self.inp(b.data[NODE].x)}
            for conv in self.convs:
                x = {k: torch.relu(v) for k, v in
                     conv(x, b.data.edge_index_dict, edge_attr_dict=b.data.edge_attr_dict).items()}
            return self.out(x[NODE]).squeeze(-1)[b.seed_pos]

    return Probe()


# ---------------------------------------------------------------- coverage of a neighbour budget (5a)

def coverage(edge_index: np.ndarray, n_nodes: int, budgets=BUDGETS, leave_out=()) -> list[dict]:
    """For each direction and budget k: how many accounts hear from all their transfers (<= k),
    and how many transfers a budget of k keeps (sum of min(degree, k)). Transfers, not distinct
    partners, are counted, because the sampler picks transfers. leave_out: accounts not counted."""
    edge_index = np.asarray(edge_index)
    keep = np.ones(n_nodes, dtype=bool)
    keep[list(leave_out)] = False
    out = []
    for et, receiver in ((SENDS, edge_index[1]), (REV, edge_index[0])):
        deg = np.bincount(receiver, minlength=n_nodes)[keep]
        deg = deg[deg > 0]
        for k in budgets:
            out.append({"direction": DIRECTION_NAMES[et], "budget": k, "accounts": int(len(deg)),
                        "accounts_complete": int((deg <= k).sum()), "transfers": int(deg.sum()),
                        "transfers_kept": int(np.minimum(deg, k).sum()),
                        "max_degree": int(deg.max()) if len(deg) else 0})
    return out
