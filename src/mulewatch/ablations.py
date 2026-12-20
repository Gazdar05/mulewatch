"""Day 16: one part of the GNN removed or changed at a time. Rules and results: docs/gnn_ablations.md.

Approved by Zayyan in the block plan (D9, D10): TRAIN holdout only (fit Sep 3-5, check Sep 6),
reported only. The frozen GNN and the neighbour budget of 25 never change because of a number here.

- The graph changes (no_graph, one_direction, no_edge_inputs, no_tree_columns) take a day graph and
  return a changed copy; the original stays as it is.
- ego_model marks the scored accounts of a batch with one extra input (1 = scored here, 0 = neighbour).
- The transfer task learns "is this transfer laundering?" and gives each account the highest score of
  the transfers it sent or received on day D, the same rule as the account-day label. Transfer labels
  are targets only, on TRAIN learning days only, and never sit inside the graph.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import pandas as pd

from mulewatch import db, gnn, graph, model, sampling, splits


# ---------------------------------------------------------------- graph changes

def _copy(g: sampling.DayGraph) -> sampling.DayGraph:
    return sampling.DayGraph(copy.copy(g.data), g.seed_index, g.y, g.day, g.window)


def _drop_edges(out: sampling.DayGraph, edge_type) -> None:
    store = out.data[edge_type]
    store.edge_index, store.edge_attr, store.edge_time = (
        store.edge_index[:, :0], store.edge_attr[:0], store.edge_time[:0])


def no_graph(g: sampling.DayGraph) -> sampling.DayGraph:
    """The same network and the same 51 inputs, but no transfer to hear from."""
    out = _copy(g)
    for et in sampling.EDGE_TYPES:
        _drop_edges(out, et)
    return out


def one_direction(g: sampling.DayGraph, keep) -> sampling.DayGraph:
    """keep = sampling.SENDS: an account hears only from its payers; sampling.REV: only from its payees."""
    out = _copy(g)
    for et in sampling.EDGE_TYPES:
        if et != keep:
            _drop_edges(out, et)
    return out


def no_edge_inputs(g: sampling.DayGraph) -> sampling.DayGraph:
    """Every transfer looks the same: amount, format, self-transfer and age are all 0."""
    out = _copy(g)
    for et in sampling.EDGE_TYPES:
        out.data[et].edge_attr = out.data[et].edge_attr * 0
    return out


def no_tree_columns(g: sampling.DayGraph) -> sampling.DayGraph:
    """Only 'active today' is left of the 51 node inputs (the 40 tree columns and their 10 empty flags are 0)."""
    out = _copy(g)
    x = out.data[sampling.NODE].x * 0
    keep = graph.NODE_INPUTS.index("active_today")
    x[:, keep] = g.data[sampling.NODE].x[:, keep]
    out.data[sampling.NODE].x = x
    return out


def ego_model(cfg: dict):
    """The same network with one more input: 1 for the accounts scored in this batch, 0 for the rest."""
    import torch

    class Ego(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = gnn.build_model(cfg, n_inputs=len(graph.NODE_INPUTS) + 1)

        def forward(self, b: sampling.Batch):
            x = b.data[sampling.NODE].x
            mark = torch.zeros(len(x), 1, dtype=x.dtype, device=x.device)
            mark[b.seed_pos] = 1
            data = copy.copy(b.data)
            data[sampling.NODE].x = torch.cat([x, mark], dim=1)
            return self.net(sampling.Batch(data, b.seed_pos, b.seed_nodes, b.y))

    return Ego()


# ---------------------------------------------------------------- transfers as targets

def transfer_labels(con, **load) -> pd.DataFrame:
    """row_id, label of every TRAIN transfer. There is deliberately no way to ask for other days."""
    con.register("part_rows", splits.load_split("train", **load)["transactions"][["row_id"]])
    try:
        return db.run(con, "ablation_transfer_labels")
    finally:
        con.unregister("part_rows")


def transfer_targets(edges: pd.DataFrame, day, seeds, labels: pd.DataFrame) -> dict:
    """The transfers of day D that touch at least one scored account, with their inputs and labels."""
    gnn.check_fit_days([day], None)  # a TRAIN learning day, or LeakageError
    start, end = sampling.window_bounds(day, 1)
    t = edges[(edges["t"] >= start) & (edges["t"] < end)]
    t = t[t["src"].isin(seeds) | t["dst"].isin(seeds)].sort_values(["t", "row_id"])
    y = t[["row_id"]].merge(labels, on="row_id", how="left", validate="one_to_one")["label"]
    if y.isna().any():
        raise ValueError("a target transfer has no label")
    return {"row_id": t["row_id"].to_numpy(), "pairs": np.stack([t["src"].to_numpy(np.int64), t["dst"].to_numpy(np.int64)]),
            "attr": graph.edge_matrix(t, day), "y": y.to_numpy(np.float32)}


@dataclass
class TransferTask:
    """A day graph plus its target transfers. seed_index and y are the accounts' (for the score)."""
    g: sampling.DayGraph
    pairs: object  # 2 x targets, node ids (payer, payee)
    target_attr: object
    target_y: object

    @property
    def day(self):
        return self.g.day

    @property
    def seed_index(self):
        return self.g.seed_index

    @property
    def y(self):
        return self.g.y


def transfer_task(g: sampling.DayGraph, targets: dict) -> TransferTask:
    import torch

    return TransferTask(g, *(torch.from_numpy(np.array(targets[k])) for k in ("pairs", "attr", "y")))


def transfer_model(cfg: dict):
    """The same network up to the account descriptions; a new head reads payer, payee and transfer."""
    import torch

    class TransferNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = gnn.build_model(cfg)
            h = cfg["model"]["hidden"]
            self.net.head = torch.nn.Sequential(torch.nn.Linear(2 * h + len(graph.EDGE_FEATURES), h), torch.nn.ReLU(),
                                                torch.nn.Linear(h, 1))

        def forward(self, b: sampling.Batch):
            x = self.net.embed(b)
            return self.net.head(torch.cat([x[b.seed_pos[0]], x[b.seed_pos[1]], b.data["target_attr"]], dim=1)).squeeze(-1).float()

    return TransferNet()


def transfer_batches(task: TransferTask, cfg: dict, seed: int, shuffle: bool):
    """Batches of target transfers with the sampled neighbourhoods of both ends (same budget, same time check)."""
    import torch
    from torch_geometric.loader import LinkNeighborLoader

    g = task.g
    torch.manual_seed(seed)
    loader = LinkNeighborLoader(g.data, num_neighbors={et: list(gnn.fanout(cfg)) for et in sampling.EDGE_TYPES},
                                edge_label_index=(sampling.SENDS, task.pairs), batch_size=cfg["path"]["batch_size"],
                                shuffle=shuffle)
    for b in loader:
        sampling.check_times(b, g.day, g.window)
        ids, pos = b[sampling.SENDS].input_id, b[sampling.SENDS].edge_label_index
        if not torch.equal(b[sampling.NODE].n_id[pos], task.pairs[:, ids]):
            raise RuntimeError("a batch does not hold the ends of its target transfers")
        b["target_attr"] = task.target_attr[ids]
        yield sampling.Batch(b, pos, ids, task.target_y[ids])


def roll_up(pairs, scores, seeds) -> np.ndarray:
    """Each account's highest transfer score, whether it paid or was paid, in the order of seeds."""
    pairs = np.asarray(pairs)
    best = pd.Series(np.tile(np.asarray(scores, dtype=float), 2)).groupby(np.concatenate([pairs[0], pairs[1]])).max()
    out = best.reindex(np.asarray(seeds))
    if out.isna().any():
        raise ValueError(f"{int(out.isna().sum())} scored accounts have no transfer on the day")
    return out.to_numpy()


def score_accounts(net, task: TransferTask, cfg: dict, device="cpu", seed: int = 0) -> np.ndarray:
    """Raw account scores of a transfer model (fixed sampling seed, so the result is repeatable)."""
    import torch

    dev = torch.device(device)
    net.eval()
    out = np.full(task.pairs.shape[1], np.nan)
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.float16, enabled=gnn._amp(cfg, dev)):
        for b in transfer_batches(task, cfg, seed=seed, shuffle=False):
            out[b.seed_nodes.numpy()] = net(gnn._to(b, dev)).float().cpu().numpy()
    if np.isnan(out).any():
        return np.full(len(task.seed_index), np.nan)  # the stability filter reports it
    return roll_up(task.pairs.numpy(), out, task.seed_index.numpy())


def transfer_training(fit_tasks) -> dict:
    """The arguments that turn gnn.train into the transfer version: model, batches, scoring, loss weight."""
    y = np.concatenate([t.target_y.numpy() for t in fit_tasks])
    return {"make_model": transfer_model, "batches": transfer_batches, "scorer": score_accounts,
            "weight": float((len(y) - y.sum()) / y.sum())}
