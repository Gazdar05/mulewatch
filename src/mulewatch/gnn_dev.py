"""Release 2 GNN: the release 1 network and training loop, on the four development checks (docs/release2_dev.md).

Three differences from release 1:
- the last layer runs in 32-bit numbers, so high scores no longer round to the same value and tie;
- the scaling and the class weight are learned again for each check, from the days before it;
- the number of epochs is fixed in advance: the check day has no labels here and stops nothing.
"""

from __future__ import annotations

import pandas as pd

from mulewatch import features, folds, gnn, graph, sampling, trees

SETTINGS = {"hidden", "layers", "aggr", "lr", "epochs", "weight"}


def config(base: dict, setting: dict, seed: int) -> dict:
    """The release 1 settings file with this setting's changes; always sampled, 25 neighbours a step."""
    if set(setting) != SETTINGS:
        raise ValueError(f"settings differ: {sorted(set(setting) ^ SETTINGS)}")
    return gnn.with_settings(base, path="sampled", seed=seed, **{k: setting[k] for k in ("hidden", "layers", "aggr", "lr")})


def build_model(cfg: dict):
    """The same network and the same starting weights as release 1, with the last layer in 32-bit."""
    import torch

    net = gnn.build_model(cfg)
    base = type(net)

    class Head32(base):
        def forward(self, b):
            x = self.embed(b)
            with torch.autocast(x.device.type, enabled=False):
                return self.head(x.float()).squeeze(-1)[b.seed_pos]

    net.__class__ = Head32
    return net


def graphs(f: folds.Fold, n_nodes: int) -> tuple[list, object]:
    """(labelled graphs of the learning days, graph of the check day without labels)."""
    learn = f.learn_rows()
    scaling = graph.fit_transforms(learn, last_day=f.day - pd.Timedelta(days=1))
    rows = f.rows[["node_id", "day", *features.FEATURES]]
    fit = [sampling.day_graph(f.edges, rows, scaling, day, own[["node_id", "day", "label"]], n_nodes=n_nodes, hubs=f.hubs)
           for day, own in learn.groupby("day")]
    check = sampling.day_graph(f.edges, rows, scaling, f.day, f.check_rows()[["node_id", "day"]], n_nodes=n_nodes)
    return fit, check


def fit(fit_graphs, cfg: dict, epochs: int, weight: str, before, device="cuda", shuffle_seed: int | None = None):
    """Train for a fixed number of epochs on graphs that must all be earlier than the day `before`."""
    before = pd.Timestamp(before)

    def day_rule(days, check_day):
        if check_day is not None or not days or min(days) < folds.FIRST_LEARN or max(days) >= before:
            raise trees.NotAllowed(f"learning days must be Sep 3 or later and before {before.date()}")

    day_rule([g.day for g in fit_graphs], None)
    if shuffle_seed is not None:
        fit_graphs = gnn.shuffled_graphs(fit_graphs, seed=shuffle_seed)
    labels = pd.concat([gnn.seed_frame(g) for g in fit_graphs], ignore_index=True)["label"]
    return gnn.train(fit_graphs, cfg, epochs=epochs, device=device, make_model=build_model,
                     weight=trees.positive_weight(labels, weight), day_rule=day_rule)


def score(net, check, cfg: dict, device="cuda") -> pd.DataFrame:
    s = gnn.score(net, check, cfg, device=device)
    return pd.DataFrame({"node_id": check.seed_index.numpy(), "day": check.day, "score": s})


def shuffled_verdict(real: float, shuffled, base_rate: float, max_mean_times_base: float) -> dict:
    """Did labels in random order score like guessing? Judged on all shuffled runs together, not on one line."""
    s = pd.Series(shuffled, dtype=float)
    out = {"real": real, "runs": len(s), "shuffled_mean": float(s.mean()), "shuffled_max": float(s.max()), "base_rate": base_rate}
    return out | {"passed": bool(real > s.max() and s.mean() < max_mean_times_base * base_rate)}
