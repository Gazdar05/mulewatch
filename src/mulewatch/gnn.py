"""Day 14: the GNN, its training loop, the TRAIN-holdout report and the run log.

Rules and plain-language reasons: docs/gnn_definition.md. Approved by Zayyan in the block plan
(2026-12-19): D2 model, D3 path rule, D4 recipe, D5 stability filter, D8 seeds, D11 shuffled labels,
D13 settings file (configs/gnn.toml), D14 run log (docs/results/gnn_runs.csv).

- The model (D2) is the trainable form of sampling.probe_model: an input layer, then `layers` steps
  of GINE convolutions (edge inputs used), one per direction ('sends', 'rev_sends'), summed, then an
  MLP head that gives one raw score (a logit) per seed. Day 14 finding: on the real Sep 3 graph a
  hub hears from up to 56,606 transfers in one direction, and adding them up in 16-bit numbers gave
  NaN. So the sums are always made in 32-bit numbers, and with norm = "layer" they are rescaled
  (LayerNorm) before each step's MLP reads them.
- Training (D4): loss = binary cross-entropy on the seeds only, positives weighted by negatives /
  positives of the FITTING seeds (model.class_weight, which refuses days outside Sep 3-6); AdamW;
  mixed precision on the GPU; gradient clipping; the order of the days is shuffled with a seed;
  early stopping on the check day (Sep 6, a TRAIN day), or a frozen number of epochs for a final
  fit. Fitting days must be TRAIN learning days, and the check day must come after all of them.
- Nothing here reads validation, test or stress: the graphs are built by the caller.
The settings, the rules and the run log need no torch; the model and training need the gnn extra.
"""

from __future__ import annotations

import copy
import hashlib
import json
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from mulewatch import graph, metrics, model, sampling

AGGRS = ("sum", "mean")
PATHS = ("full", "sampled")
PRECISIONS = ("amp", "fp32")
NORMS = ("layer", "none")
SCHEMA = {
    "model": {"hidden": int, "layers": int, "aggr": str, "norm": str},
    "train": {"lr": float, "weight_decay": float, "clip": float, "precision": str, "seed": int},
    "path": {"main": str, "batch_size": int, "fanout_per_step": int},
    "full": {"max_epochs": int, "patience": int},
    "sampled": {"max_epochs": int, "patience": int},
    "stability": {"max_abs_score": float, "diverge_ratio": float},
    "agree": {"max_pr_auc_diff": float, "min_shared_top100": int},
}
TRIES = 8  # validation tries of the GNN (docs/model_plan_v2.json)
CHOICES = {("model", "aggr"): AGGRS, ("model", "norm"): NORMS, ("train", "precision"): PRECISIONS,
           ("path", "main"): PATHS + ("undecided",)}
# Short names for with_settings(): hidden=128, path="sampled", full_patience=10, ...
FLAT = {key: (section, key) for section, keys in SCHEMA.items() for key in keys
        if section in ("model", "train", "stability") or (section == "path" and key != "main")}
FLAT |= {"path": ("path", "main")}
FLAT |= {f"{s}_{k}": (s, k) for s in ("full", "sampled") for k in SCHEMA[s]}


# ---------------------------------------------------------------- settings (configs/gnn.toml)

def _check(cfg: dict) -> dict:
    unknown = sorted(set(cfg) - set(SCHEMA)) + sorted(
        f"{s}.{k}" for s in SCHEMA if s in cfg for k in set(cfg[s]) - set(SCHEMA[s]))
    if unknown:
        raise ValueError(f"unknown settings {unknown}")
    missing = [f"{s}.{k}" for s, keys in SCHEMA.items() for k in keys if k not in cfg.get(s, {})]
    if missing:
        raise ValueError(f"missing settings {missing}")
    out = copy.deepcopy(cfg)
    for s, keys in SCHEMA.items():
        for k, kind in keys.items():
            v = out[s][k]
            if kind is float and isinstance(v, int) and not isinstance(v, bool):
                v = out[s][k] = float(v)
            if not isinstance(v, kind) or isinstance(v, bool):
                raise ValueError(f"{s}.{k} must be {kind.__name__}, got {v!r}")
            if (s, k) in CHOICES and v not in CHOICES[(s, k)]:
                raise ValueError(f"{s}.{k} must be one of {CHOICES[(s, k)]}, got {v!r}")
            if kind in (int, float) and k != "seed" and v <= 0:
                raise ValueError(f"{s}.{k} must be above 0, got {v!r}")
    return out


def load_config(path) -> dict:
    with open(path, "rb") as f:
        return _check(tomllib.load(f))


def with_settings(cfg: dict, **changes) -> dict:
    """A checked copy with some settings changed, by short name (see FLAT). The input is unchanged."""
    out = copy.deepcopy(cfg)
    for name, value in changes.items():
        section, key = FLAT[name]
        out[section][key] = value
    return _check(out)


def config_checksum(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest()


def training_checksum(cfg: dict) -> str:
    """The settings checksum without [agree], which judges two finished fits and changes no training."""
    return config_checksum({k: v for k, v in cfg.items() if k != "agree"})


def fanout(cfg: dict) -> tuple[int, ...]:
    """The neighbour budget for each step: the same fixed budget at every step (one per layer)."""
    return (cfg["path"]["fanout_per_step"],) * cfg["model"]["layers"]


# ---------------------------------------------------------------- rules that need no torch

def check_fit_days(fit_days, check_day) -> None:
    """Fitting days must be TRAIN learning days (Sep 3-6); the check day too, after every fitted day."""
    fit = [pd.Timestamp(d) for d in fit_days]
    if not fit:
        raise ValueError("no fitting days")
    lo, hi = pd.Timestamp(model.LEARN_START), pd.Timestamp(model.LEARN_END)
    every = fit + ([pd.Timestamp(check_day)] if check_day is not None else [])
    bad = [str(d.date()) for d in every if d < lo or d > hi]
    if bad:
        raise model.LeakageError(f"days {bad} are outside the TRAIN learning days {model.LEARN_START} to {model.LEARN_END}")
    if check_day is not None and pd.Timestamp(check_day) <= max(fit):
        raise model.LeakageError("the check day must come after every fitted day")


def pos_weight(fit_seeds: pd.DataFrame) -> float:
    """Negatives per positive among the fitting seeds (refuses days outside Sep 3-6)."""
    return model.class_weight(fit_seeds)


def day_order(n_days: int, seed: int, epoch: int) -> list[int]:
    return np.random.default_rng([seed, epoch]).permutation(n_days).tolist()


def shuffled_label_arrays(labels, seed: int) -> list[np.ndarray]:
    """The labels of all fitting days put in a random order (same count of positives); the D11 check."""
    lengths = [len(a) for a in labels]
    mixed = np.random.default_rng(seed).permutation(np.concatenate([np.asarray(a) for a in labels]))
    return [part.copy() for part in np.split(mixed, np.cumsum(lengths)[:-1])]


def stability(losses, scores, max_abs_score: float, diverge_ratio: float) -> tuple[bool, str]:
    """The D5 filter: (stable, reason). Unstable = a non-finite loss or score, a raw score above the
    limit, or a mean loss over the last 5 epochs above diverge_ratio x the lowest loss."""
    losses = np.asarray(losses, dtype=float)
    scores = np.asarray(scores, dtype=float)
    if not np.isfinite(losses).all():
        return False, "non-finite training loss"
    if not np.isfinite(scores).all():
        return False, "non-finite score"
    if np.abs(scores).max() > max_abs_score:
        return False, f"exploding scores (largest {np.abs(scores).max():.1f} > {max_abs_score})"
    if losses[-5:].mean() > diverge_ratio * losses.min():
        return False, f"diverging loss (last 5 epochs {losses[-5:].mean():.4f} > {diverge_ratio} x {losses.min():.4f})"
    return True, ""


def path_rule(full: dict, sampled: dict) -> str:
    """D3: the higher Sep 6 PR-AUC wins; if sampled is higher but full is inside sampled's 95% range,
    the full batch wins (it keeps every transfer)."""
    if full["pr_auc"] >= sampled["pr_auc"]:
        return "full"
    return "full" if full["pr_auc"] >= sampled["pr_auc_low"] else "sampled"


def _simplest_first(runs: pd.DataFrame) -> pd.DataFrame:
    """D7 order: fewer layers, smaller width, mean before sum, larger learning rate."""
    key = runs.assign(_sum=runs["aggr"] == "sum", _rate=-runs["lr"])
    return runs.loc[key.sort_values(["layers", "hidden", "_sum", "_rate"], kind="stable").index]


def pick_tries(grid: pd.DataFrame, seed_noise: float, n: int = TRIES) -> tuple[pd.DataFrame, dict]:
    """D5: the top n stable settings by TRAIN-holdout PR-AUC. If they are within seed noise of each
    other, the best setting of each width x layers x aggregation instead (8 different shapes)."""
    ok = grid[grid["stable"].astype(bool)].sort_values("pr_auc", ascending=False, kind="stable")
    if len(ok) < n:
        raise ValueError(f"only {len(ok)} stable settings, need {n}")
    top = ok.head(n)
    span = float(top["pr_auc"].iloc[0] - top["pr_auc"].iloc[-1])
    facts = {"top8_span": span, "seed_noise": float(seed_noise)}
    if span > seed_noise:
        return top, facts | {"rule": "top 8", "reason": f"the top {n} span {span:.4f}, wider than the seed noise of "
                             f"{seed_noise:.4f}, so they are not near-copies and the top {n} are used"}
    shapes = ok.drop_duplicates(["hidden", "layers", "aggr"])
    if len(shapes) != n:
        raise ValueError(f"{len(shapes)} different shapes, the diversity rule needs {n}")
    return shapes, facts | {"rule": "diverse", "reason": f"the top {n} span {span:.4f}, within the seed noise of "
                            f"{seed_noise:.4f}, so the best setting of each width x layers x aggregation is used"}


def rule_p(tries: pd.DataFrame) -> str:
    """D7: the simplest try whose validation PR-AUC reaches the lower 95% end of the best try."""
    low = tries.loc[tries["pr_auc"].idxmax(), "pr_auc_low"]
    t = _simplest_first(tries)
    return str(t.loc[t["pr_auc"] >= low, "try"].iloc[0])


def fits_agree(a: pd.DataFrame, b: pd.DataFrame, pr_auc_a: float, pr_auc_b: float, line: dict) -> dict:
    """D8: do two fits of the same settings agree? a, b: node_id, day, score. Both conditions of the
    [agree] section must hold; the shared top 100 is the worst day's number."""
    key = ["node_id", "day"]
    m = a[key + ["score"]].merge(b[key + ["score"]], on=key, suffixes=("_a", "_b"), validate="one_to_one")
    if not len(m) == len(a) == len(b):
        raise ValueError("the two fits did not score the same account-days")
    shared = min(len(set(d.nlargest(100, "score_a").index) & set(d.nlargest(100, "score_b").index))
                 for _, d in m.groupby("day"))
    diff = abs(pr_auc_a - pr_auc_b)
    return {"agree": bool(diff <= line["max_pr_auc_diff"] and shared >= line["min_shared_top100"]),
            "pr_auc_diff": float(diff), "shared_top100": int(shared),
            "largest_score_diff": float((m["score_a"] - m["score_b"]).abs().max()),
            "identical_scores": bool((m["score_a"] == m["score_b"]).all())}


def holdout_report(fit_seeds: pd.DataFrame, check_seeds: pd.DataFrame, scores, draws: int = metrics.DRAWS) -> dict:
    """Sep 6 (TRAIN) numbers for one run. New accounts = never positive among the fitting seeds."""
    scores = np.asarray(scores, dtype=float)
    if len(scores) != len(check_seeds):
        raise ValueError(f"{len(scores)} scores for {len(check_seeds)} check seeds")
    y = check_seeds["label"].to_numpy(dtype=float)
    known = check_seeds["node_id"].isin(model.known_accounts(fit_seeds)).to_numpy()
    out = {"check_rows": len(y), "positives": int(y.sum()), "base_rate": float(y.mean()),
           "known_positives": int(y[known].sum()), "new_positives": int(y[~known].sum()),
           "pr_auc": metrics.pr_auc(y, scores), "pr_auc_new": metrics.pr_auc(y[~known], scores[~known]),
           "max_abs_score": float(np.abs(scores).max()) if np.isfinite(scores).all() else float("nan"),
           "pr_auc_low": float("nan"), "pr_auc_high": float("nan")}
    if draws and np.isfinite(scores).all():
        frame = check_seeds[["node_id", "day", "label"]].assign(score=scores).reset_index(drop=True)
        b = metrics.bootstrap(frame, draws=draws)
        out["pr_auc_low"], out["pr_auc_high"] = b["pr_auc_low"], b["pr_auc_high"]
    return out


# ---------------------------------------------------------------- the run log

RUN_COLUMNS = (
    "run_id", "kind", "note", "written_on", "git_commit", "uncommitted_code", "config_sha256",
    "edges_sha256", "seeds_sha256", "seed", "path", "hidden", "layers", "aggr", "norm", "lr", "precision",
    "fanout", "pos_weight", "best_epoch", "epochs_run", "seconds", "peak_mib", "fit_rows", "fit_positives",
    "check_rows", "positives", "base_rate", "known_positives", "new_positives", "pr_auc", "pr_auc_low",
    "pr_auc_high", "pr_auc_new", "max_abs_score", "stable", "unstable_reason",
)


def append_run(path, row: dict) -> None:
    """Add one run to the log. Every column is required; a run_id is never replaced."""
    path = Path(path)
    if set(row) != set(RUN_COLUMNS):
        raise ValueError(f"run log columns differ: extra {sorted(set(row) - set(RUN_COLUMNS))}, "
                         f"missing {sorted(set(RUN_COLUMNS) - set(row))}")
    exists = path.exists()
    if exists and row["run_id"] in set(pd.read_csv(path, usecols=["run_id"])["run_id"].astype(str)):
        raise ValueError(f"run {row['run_id']!r} is already in {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row])[list(RUN_COLUMNS)].to_csv(path, mode="a", header=not exists, index=False,
                                                  float_format="%.6g", lineterminator="\n")


# ---------------------------------------------------------------- the model (needs the gnn extra)

def build_model(cfg: dict, n_inputs: int = len(graph.NODE_INPUTS), edge_dim: int = len(graph.EDGE_FEATURES)):
    import torch
    from torch_geometric.nn import GINEConv, HeteroConv

    m = cfg["model"]
    hidden, pyg_aggr = m["hidden"], {"sum": "add", "mean": "mean"}[m["aggr"]]
    torch.manual_seed(cfg["train"]["seed"])

    def mlp():
        first = []
        if m["norm"] == "layer":
            first = [torch.nn.LayerNorm(hidden)]
            first[0].in_features = hidden  # GINEConv reads the input width from the first module
        return torch.nn.Sequential(*first, torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
                                   torch.nn.Linear(hidden, hidden))

    class MuleGNN(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = torch.nn.Linear(n_inputs, hidden)
            self.convs = torch.nn.ModuleList(
                HeteroConv({et: GINEConv(mlp(), edge_dim=edge_dim, aggr=pyg_aggr) for et in sampling.EDGE_TYPES},
                           aggr="sum")
                for _ in range(m["layers"]))
            self.head = torch.nn.Sequential(torch.nn.Linear(hidden, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 1))

        def embed(self, b: sampling.Batch):
            """The description of every account in the batch, after the message steps."""
            x = self.inp(b.data[sampling.NODE].x)
            for conv in self.convs:
                # x in float32, so each message and each sum over a hub's transfers is made in 32-bit numbers
                out = conv({sampling.NODE: x.float()}, b.data.edge_index_dict, edge_attr_dict=b.data.edge_attr_dict)
                x = torch.relu(out[sampling.NODE])
            return x

        def forward(self, b: sampling.Batch):
            return self.head(self.embed(b)).squeeze(-1)[b.seed_pos].float()

    return MuleGNN()


# ---------------------------------------------------------------- training and scoring

@dataclass
class FitResult:
    model: object
    best_epoch: int
    epochs_run: int
    history: list  # one dict per epoch: epoch, loss, check_pr_auc (NaN without a check day)
    pos_weight: float
    seconds: float
    peak_mib: float  # GPU peak memory allocated; NaN on the CPU


def seed_frame(g: sampling.DayGraph) -> pd.DataFrame:
    if g.y is None:
        raise ValueError(f"the graph of {g.day.date()} has no labels")
    return pd.DataFrame({"node_id": g.seed_index.numpy().astype(np.int64), "day": g.day,
                         "label": g.y.numpy().astype(np.int64)})


def shuffled_graphs(graphs, seed: int) -> list:
    """The same graphs with the fitting labels in a random order (D11)."""
    import torch

    new = shuffled_label_arrays([g.y.numpy() for g in graphs], seed)
    return [sampling.DayGraph(g.data, g.seed_index, torch.from_numpy(y), g.day, g.window) for g, y in zip(graphs, new)]


def _main_path(cfg: dict) -> str:
    path = cfg["path"]["main"]
    if path not in PATHS:
        raise ValueError("the path is undecided: pass path='full' or path='sampled'")
    return path


def _batches(g, cfg: dict, seed: int, shuffle: bool):
    if _main_path(cfg) == "full":
        yield sampling.full_batch(g)
    else:
        yield from sampling.sampled_batches(g, fanout(cfg), cfg["path"]["batch_size"], seed=seed, shuffle=shuffle)


def _to(b: sampling.Batch, dev) -> sampling.Batch:
    """A copy of the batch on the device; the stored day graph itself stays where it is."""
    return sampling.Batch(copy.copy(b.data).to(dev), b.seed_pos.to(dev), b.seed_nodes,
                          None if b.y is None else b.y.to(dev))


def _amp(cfg: dict, dev) -> bool:
    return cfg["train"]["precision"] == "amp" and dev.type == "cuda"


def _batch_seed(seed: int, epoch: int, day: int) -> int:
    return seed * 1_000_003 + epoch * 1_009 + day


def score(net, g: sampling.DayGraph, cfg: dict, device="cpu", seed: int = 0) -> np.ndarray:
    """Raw scores (logits) of the seeds of g, in the order of g.seed_index. Sampled scoring uses a
    fixed seed, so the same model always gives the same scores."""
    import torch

    dev = torch.device(device)
    net.eval()
    seeds = g.seed_index.numpy()
    if len(seeds) > 1 and not (np.diff(seeds) > 0).all():
        raise ValueError("seed ids must be sorted and unique")
    out = np.full(len(seeds), np.nan)
    filled = np.zeros(len(seeds), dtype=int)
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.float16, enabled=_amp(cfg, dev)):
        for b in _batches(g, cfg, seed=seed, shuffle=False):
            idx = np.searchsorted(seeds, b.seed_nodes.numpy())
            out[idx] = net(_to(b, dev)).float().cpu().numpy()
            filled[idx] += 1
    if not (filled == 1).all():
        raise RuntimeError("some seeds were scored zero or several times")
    return out


def train(fit_graphs, cfg: dict, check_graph=None, epochs: int | None = None, device="cpu", log=None,
          make_model=None, batches=None, scorer=None, weight: float | None = None, day_rule=None) -> FitResult:
    """Fit a new model on the labelled seeds of fit_graphs.

    Either check_graph (early stopping on its PR-AUC; the best epoch's weights are kept) or epochs
    (a frozen number, for a final fit) must be given, never both. make_model, batches, scorer and
    weight are for the Day 16 ablations, day_rule for release 2; without them this is the Day 14 training.
    """
    import torch

    if (check_graph is None) == (epochs is None):
        raise ValueError("give either a check graph (early stopping) or a frozen number of epochs, not both")
    (day_rule or check_fit_days)([g.day for g in fit_graphs], None if check_graph is None else check_graph.day)
    make_model, batches, scorer = make_model or build_model, batches or _batches, scorer or score
    if weight is None:
        weight = pos_weight(pd.concat([seed_frame(g) for g in fit_graphs], ignore_index=True))
    dev = torch.device(device)
    path, seed = _main_path(cfg), cfg["train"]["seed"]
    max_epochs = epochs if epochs is not None else cfg[path]["max_epochs"]
    patience = cfg[path]["patience"]

    net = make_model(cfg).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])
    amp = _amp(cfg, dev)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, device=dev))
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    start = time.perf_counter()
    history, best, best_epoch, best_state = [], -np.inf, 0, None
    for epoch in range(1, max_epochs + 1):
        net.train()
        total, count = 0.0, 0
        for i in day_order(len(fit_graphs), seed, epoch):
            for b in batches(fit_graphs[i], cfg, seed=_batch_seed(seed, epoch, i), shuffle=True):
                b = _to(b, dev)
                with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                    logits = net(b)
                loss = loss_fn(logits.float(), b.y)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["train"]["clip"])
                scaler.step(opt)
                scaler.update()
                total += float(loss.detach()) * len(b.y)
                count += len(b.y)
        row = {"epoch": epoch, "loss": total / count, "check_pr_auc": float("nan")}
        if check_graph is not None:
            s = scorer(net, check_graph, cfg, device=dev)
            if np.isfinite(s).all():
                row["check_pr_auc"] = metrics.pr_auc(check_graph.y.numpy(), s)
        history.append(row)
        if log:
            log(row)
        if not np.isfinite(row["loss"]):
            break
        if check_graph is None:
            best_epoch = epoch
        elif row["check_pr_auc"] > best:
            best, best_epoch = row["check_pr_auc"], epoch
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        elif epoch - best_epoch >= patience:
            break
    if best_state is not None:
        net.load_state_dict(best_state)
    seconds = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == "cuda" else float("nan")
    return FitResult(net, best_epoch, len(history), history, weight, seconds, peak)


# ---------------------------------------------------------------- the frozen model file

def save_model(net, cfg: dict, path) -> str:
    """Write the weights and the checksum of their settings; returns the file's sha256."""
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    weights = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    torch.save({"weights": weights, "training_config_sha256": training_checksum(cfg)}, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_model(path, cfg: dict, sha256: str):
    """The saved network on the CPU. Refuses another file or other settings."""
    import torch

    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        raise ValueError(f"{path.name} does not have the recorded sha256")
    saved = torch.load(path, weights_only=True, map_location="cpu")
    if saved["training_config_sha256"] != training_checksum(cfg):
        raise ValueError(f"{path.name} was fitted with other settings")
    net = build_model(cfg)
    net.load_state_dict(saved["weights"])
    return net.eval()
