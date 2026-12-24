"""Release 2 GNN: the release 1 network and training loop, on the four development checks (docs/release2_dev.md).

Three differences from release 1:
- the last layer runs in 32-bit numbers, so high scores no longer round to the same value and tie;
- the scaling and the class weight are learned again for each check, from the days before it;
- the number of epochs is fixed in advance: the check day has no labels here and stops nothing.
"""

from __future__ import annotations

import copy
import gc
import math
import os
import queue
import threading
from pathlib import Path

import numpy as np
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


# ---------------------------------------------------------------- HI-Medium: one day in memory at a time

class DiskGraphs:
    """Day graphs kept on disk. Asking for one loads it and lets go of the one before, so memory holds a single day."""

    def __init__(self, folder, days):
        self.folder, self.days, self._held = Path(folder), [str(pd.Timestamp(d).date()) for d in days], (None, None)

    def __len__(self):
        return len(self.days)

    def path(self, day) -> Path:
        return self.folder / f"graph_{day}.pt"

    def save(self, g: sampling.DayGraph) -> None:
        import torch

        self.folder.mkdir(parents=True, exist_ok=True)
        path, part = self.path(str(g.day.date())), self.folder / "unfinished.pt"
        arrays = {"x": g.data[sampling.NODE].x, "seeds": g.seed_index, "y": g.y, "window": g.window}
        s = g.data[sampling.SENDS]  # the other direction is the same transfers flipped, so it is not stored
        torch.save(arrays | {"edge_index": s.edge_index, "edge_attr": s.edge_attr, "edge_time": s.edge_time}, part)
        os.replace(part, path)

    def let_go(self) -> None:
        """Forget the day in memory, about 1 GB on HI-Medium."""
        self._held = (None, None)
        gc.collect()  # the batch maker leaves reference loops, so without this old days pile up in memory

    def __getitem__(self, i: int) -> sampling.DayGraph:
        import torch
        from torch_geometric.data import HeteroData

        day = self.days[i]
        if self._held[0] != day:
            self.let_go()
            a = torch.load(self.path(day), weights_only=True)
            data = HeteroData()
            data[sampling.NODE].x = a["x"]
            for et, ei in ((sampling.SENDS, a["edge_index"]), (sampling.REV, a["edge_index"].flip(0))):
                data[et].edge_index, data[et].edge_attr, data[et].edge_time = ei, a["edge_attr"], a["edge_time"]
            sampling.check_times(data, day, a["window"])
            self._held = (day, sampling.DayGraph(data, a["seeds"], a["y"], pd.Timestamp(day), a["window"]))
        return self._held[1]


def scaling_by_column(read) -> dict:
    """graph.fit_transforms for tables too big for memory: read(column) gives that column of the learning rows."""
    mean, std, rows = {}, {}, 0
    for c in features.FEATURES:
        v = np.asarray(read(c), dtype=float)
        v = pd.Series(v if c in graph.NOT_LOGGED else graph._signed_log(v))
        s = float(v.std(skipna=True, ddof=0))
        mean[c], std[c], rows = float(v.mean(skipna=True)), 1.0 if s == 0 or np.isnan(s) else s, len(v)
    return {"mean": mean, "std": std, "rows": rows, "not_logged": list(graph.NOT_LOGGED), "empty_columns": list(graph.EMPTY_COLUMNS)}


class _Helper:
    """One thread that stays for the whole run. Each new thread that uses PyTorch gets its own pool of processor
    threads, and those stay behind when it ends: a new helper for every day grew memory without end (docs/gnn_memory_growth.md)."""

    def __init__(self):
        self._jobs, self._free, self._thread = queue.SimpleQueue(), threading.Lock(), None

    def run(self, job) -> threading.Event | None:
        """Do the job on the helper and return the event that says it is finished, or None if the helper is busy."""
        if not self._free.acquire(blocking=False):
            return None
        if self._thread is None:
            self._thread = threading.Thread(target=self._work, daemon=True)
            self._thread.start()
        done = threading.Event()
        self._jobs.put((job, done))
        return done

    def _work(self) -> None:
        while True:
            job, done = self._jobs.get()
            job()
            job = None  # a finished job holds its day, about 1 GB
            self._free.release()
            done.set()
            done = None


_HELPER = _Helper()


def ahead(batches, held: int):
    """The same items in the same order, made by one helper thread while the GPU works on the one before."""
    box, stop, end = queue.Queue(maxsize=held), threading.Event(), object()

    def put(item) -> None:
        while not stop.is_set():
            try:
                return box.put(item, timeout=0.1)
            except queue.Full:
                pass

    def make() -> None:
        try:
            for b in batches:
                put((b, None))
                if stop.is_set():
                    return
            put((end, None))
        except BaseException as err:  # handed to the reader, which raises it
            put((end, err))

    done = _HELPER.run(make)
    if done is None:  # two streams at once: the second gets a thread of its own, so they never wait for each other
        spare = threading.Thread(target=make, daemon=True)
        spare.start()
    try:
        while True:
            b, err = box.get()
            if err is not None:
                raise err
            if b is end:
                return
            yield b
    finally:
        stop.set()
        done.wait() if done else spare.join()


def net_from_state(state_path, cfg: dict, device="cuda"):
    """The model saved in a fit_epochs state file, ready to score. Used when a run stopped after its last epoch's
    state was saved but before it was scored, so no epoch is left to run."""
    import torch

    net = build_model(cfg).to(torch.device(device))
    net.load_state_dict(torch.load(state_path, map_location=device, weights_only=True)["net"])
    return net.eval()


def fit_epochs(fit_graphs, days, cfg: dict, epochs: int, weight: float, before, after_epoch, device="cuda",
               smooth: bool = False, state_path=None, shuffled_labels=None, ahead_by: int = 0, first=folds.FIRST_LEARN):
    """gnn.train for a fixed number of epochs, for graphs that do not fit in memory together.

    after_epoch(net, epoch) is called after every epoch. state_path: where to save the training state after each
    epoch, so a stopped run continues with the same batches. smooth: the learning rate falls along a half cosine and
    after_epoch gets a running average of the weights. shuffled_labels: labels per day that replace the real ones.
    ahead_by: how many batches a helper thread prepares in advance (same batches, same model).
    first: the first day with a full history, Sep 3 except on HI-Large, whose file starts on Aug 1."""
    import torch

    before, first_day = pd.Timestamp(before), pd.Timestamp(first)
    if len(days) != len(fit_graphs) or min(map(pd.Timestamp, days)) < first_day or max(map(pd.Timestamp, days)) >= before:
        raise trees.NotAllowed(f"learning days must be {first_day.date()} or later and before {before.date()}")
    dev = torch.device(device)
    amp, seed, size = gnn._amp(cfg, dev), cfg["train"]["seed"], cfg["path"]["batch_size"]
    net = build_model(cfg).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, device=dev))
    average = copy.deepcopy(net) if smooth else None
    steps = epochs * sum(math.ceil(len(fit_graphs[i].seed_index) / size) for i in range(len(days))) if smooth else 0
    key, next_epoch, step, losses = {"cfg": gnn.training_checksum(cfg), "epochs": epochs, "days": [str(pd.Timestamp(d).date()) for d in days], "weight": float(weight), "smooth": smooth}, 1, 0, []
    if state_path and Path(state_path).exists():
        s = torch.load(state_path, map_location=dev, weights_only=True)
        if s["key"] != key:
            raise ValueError(f"{state_path} belongs to another run")
        net.load_state_dict(s["net"]), opt.load_state_dict(s["opt"]), scaler.load_state_dict(s["scaler"])
        if smooth:
            average.load_state_dict(s["average"])
        next_epoch, step, losses = s["epoch"] + 1, s["step"], s["losses"]
    for epoch in range(next_epoch, epochs + 1):
        net.train()
        total = count = 0
        for i in gnn.day_order(len(days), seed, epoch):
            g = fit_graphs[i]
            if shuffled_labels is not None:
                g = sampling.DayGraph(g.data, g.seed_index, torch.from_numpy(shuffled_labels[i]), g.day, g.window)
            made = gnn._batches(g, cfg, seed=gnn._batch_seed(seed, epoch, i), shuffle=True)
            for b in ahead(made, ahead_by) if ahead_by else made:
                b = gnn._to(b, dev)
                if smooth:
                    for group in opt.param_groups:
                        group["lr"] = cfg["train"]["lr"] * 0.5 * (1 + math.cos(math.pi * step / steps))
                with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                    logits = net(b)
                loss = loss_fn(logits.float(), b.y)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["train"]["clip"])
                scaler.step(opt)
                scaler.update()
                step += 1
                if smooth:
                    decay = min(0.999, (1 + step) / (10 + step))
                    with torch.no_grad():
                        for a, p in zip(average.parameters(), net.parameters()):
                            a.lerp_(p, 1 - decay)
                total, count = total + float(loss.detach()) * len(b.y), count + len(b.y)
            g = b = made = None
        losses.append(total / count)
        if not np.isfinite(losses[-1]):
            raise FloatingPointError(f"the loss is not a number after epoch {epoch}")
        after_epoch(average if smooth else net, epoch)
        if state_path:
            state = {"key": key, "epoch": epoch, "step": step, "losses": losses, "net": net.state_dict(), "opt": opt.state_dict(),
                     "scaler": scaler.state_dict()} | ({"average": average.state_dict()} if smooth else {})
            part = Path(str(state_path) + ".part")
            torch.save(state, part)
            os.replace(part, state_path)
    return losses
