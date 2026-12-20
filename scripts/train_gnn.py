"""Day 14: train the GNN on the TRAIN holdout only (fit Sep 3-5, check Sep 6). Rules: docs/gnn_definition.md.

Run each step on its own, in this order:
  .venv/Scripts/python scripts/train_gnn.py path      D3: both paths on the default settings -> the main path
  .venv/Scripts/python scripts/train_gnn.py shuffled  D11: labels in random order, 3 seeds, fixed epochs (must score like guessing)
  .venv/Scripts/python scripts/train_gnn.py untrained random weights, never trained, 10 seeds (what chance looks like)
  .venv/Scripts/python scripts/train_gnn.py seeds     D8: the default settings with 3 seeds (seed noise)
  .venv/Scripts/python scripts/train_gnn.py grid      D5: 16 settings, stability filter (D6 for width 128 x 3 layers)
Every run adds one row to docs/results/gnn_runs.csv and writes runs/<run_id>.json (gitignored).
Validation, test and stress are never read here: only the TRAIN edges and TRAIN feature rows are loaded.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed by deterministic mode on CUDA

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from mulewatch import baselines, db, features, gnn, graph, sampling  # noqa: E402

CONFIG = ROOT / "configs" / "gnn.toml"
RUNS_CSV = ROOT / "docs" / "results" / "gnn_runs.csv"
RUNS_DIR = ROOT / "runs"
GRAPH_MANIFEST = ROOT / "docs" / "graph_manifest.json"
FILES = dict(out_dir=ROOT / "data" / "splits", manifest_path=ROOT / "docs" / "split_manifest.json")
SAVED = dict(features_dir=ROOT / "data" / "features", manifest_path=ROOT / "docs" / "feature_manifest.json")
FIT_DAYS = ("2022-09-03", "2022-09-04", "2022-09-05")
CHECK_DAY = "2022-09-06"
FIT_LINE_MIB = 6500  # above this a run is not a real fit on this GPU (docs/gnn_memory.md)
SEEDS = (0, 1, 2)
GRID = [dict(hidden=h, layers=l, aggr=a, lr=lr)
        for h, l, a, lr in itertools.product((64, 128), (2, 3), ("sum", "mean"), (1e-3, 3e-4))]
SAMPLED_IF_FULL = {(128, 3)}  # D6: 7,158 MiB in full batch on the largest window (docs/gnn_memory.md)
SHUFFLE_STOP = 2.0  # D11: shuffled-label PR-AUC must stay below 2 x the base rate
# D11 as approved by Zayyan after the hard stop of 2026-12-19: the first version picked the best of
# 19 epochs using the real Sep 6 labels (0.0140, a selection effect). Now shuffled labels are trained
# for the fixed number of epochs that the default sampled holdout run chose, and scored once.
DEFAULT_SAMPLED_RUN = "path-sampled-h64-l2-sum-lr0.001-s0"
UNTRAINED_SEEDS = tuple(range(10))
LEAK_STOP = 0.70  # any holdout PR-AUC above this stops the block (hard stop)


# ---------------------------------------------------------------- pure parts (tested without torch)

def grid_path(setting: dict, main: str) -> str:
    """D6: when the full batch is the main path, width 128 with 3 layers runs sampled."""
    return "sampled" if main == "full" and (setting["hidden"], setting["layers"]) in SAMPLED_IF_FULL else main


def run_id(kind: str, cfg: dict) -> str:
    m, t = cfg["model"], cfg["train"]
    return f"{kind}-{cfg['path']['main']}-h{m['hidden']}-l{m['layers']}-{m['aggr']}-lr{t['lr']:g}-s{t['seed']}"


def fixed_epochs(runs_csv) -> int:
    """The best epoch of the default sampled holdout run: the fixed length of the shuffled check."""
    runs = pd.read_csv(runs_csv)
    return int(runs.loc[runs["run_id"] == DEFAULT_SAMPLED_RUN, "best_epoch"].item())


def stop_reasons(report: dict, kind: str) -> list[str]:
    """Hard stops of the block plan that a single holdout run can trigger."""
    out = []
    if kind == "untrained":
        return out  # descriptive only: random weights, no label used
    if kind.startswith("shuffled"):
        if report["pr_auc"] >= SHUFFLE_STOP * report["base_rate"]:
            out.append(f"shuffled-label PR-AUC {report['pr_auc']:.4f} is not below {SHUFFLE_STOP} x base rate "
                       f"{report['base_rate']:.4f}: information may be leaking")
        return out
    if report["pr_auc"] > LEAK_STOP:
        out.append(f"holdout PR-AUC {report['pr_auc']:.4f} is above {LEAK_STOP}: check for leakage")
    if report["pr_auc_new"] > report["pr_auc"]:
        out.append(f"new accounts ({report['pr_auc_new']:.4f}) score above all accounts ({report['pr_auc']:.4f})")
    return out


# ---------------------------------------------------------------- loading (TRAIN only)

def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def load_graphs(window_of=lambda day: graph.WINDOW, extra=None):
    """The day graphs of Sep 3-6 (TRAIN), seeds = the tree's learning rows, checked against Day 12.

    window_of and extra(con, edges) are for the Day 16 ablations: another window, or more TRAIN data
    read from the same connection and returned under checks["extra"]."""
    import build_graph as bg

    manifest = json.loads(GRAPH_MANIFEST.read_text(encoding="utf-8"))
    con = db.connect(ROOT / "data" / "mulewatch.duckdb", read_only=True)
    n_nodes = int(con.execute("SELECT count(*) FROM accounts").fetchone()[0])
    hubs = set(con.execute("SELECT node_id FROM accounts WHERE is_hub").df()["node_id"].astype(int))
    edges = bg.read_edges("train")
    edges_sha = bg.edges_checksum(edges)
    if edges_sha != manifest["parts"]["train"]["checksum"]:
        raise SystemExit("TRAIN edges differ from docs/graph_manifest.json")
    rows = features.load_features("train", **SAVED, short_history=True)
    truth = baselines.truth(con, "train", **FILES)
    graphs, seeds_all = {}, []
    for day in FIT_DAYS + (CHECK_DAY,):
        seeds = graph.seed_rows(rows, truth, day)
        seeds_all.append(seeds)
        graphs[day] = sampling.day_graph(edges, rows, manifest["scaling"], day, seeds, n_nodes=n_nodes,
                                          window=window_of(day), hubs=hubs)
    seeds_sha = bg.keys_checksum(pd.concat(seeds_all, ignore_index=True))
    if seeds_sha != manifest["seeds"]["checksum"]:
        raise SystemExit("seed rows differ from docs/graph_manifest.json")
    checks = {"edges_sha256": edges_sha, "seeds_sha256": seeds_sha}
    return graphs, checks if extra is None else checks | {"extra": extra(con, edges)}


# ---------------------------------------------------------------- one run

def setup_gpu():
    import torch

    from mulewatch import gpu_guard

    free = gpu_guard.check_now()
    torch.use_deterministic_algorithms(True, warn_only=True)  # deterministic where supported (D8)
    torch.backends.cudnn.benchmark = False
    total = torch.cuda.get_device_properties(0).total_memory / 2**20
    torch.cuda.set_per_process_memory_fraction(min(1.0, FIT_LINE_MIB / total))  # above the line: an error, not a spill
    return free


def _untrained(cfg: dict, fit) -> gnn.FitResult:
    """Random weights, never trained: what chance looks like with these inputs (no label is used)."""
    import time

    import torch

    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    net = gnn.build_model(cfg).to("cuda")
    weight = gnn.pos_weight(pd.concat([gnn.seed_frame(g) for g in fit], ignore_index=True))
    return gnn.FitResult(net, 0, 0, [], weight, time.perf_counter() - start, torch.cuda.max_memory_allocated() / 2**20)


def one_run(kind: str, cfg: dict, graphs: dict, checks: dict, note: str = "", shuffle_seed: int | None = None,
            epochs: int | None = None, name: str | None = None, csv: Path = RUNS_CSV, **train_args) -> dict:
    """One holdout run. With epochs: a fixed number of epochs, no early stopping, scored once on Sep 6.
    kind 'untrained': no training at all. name, csv and train_args are for the Day 16 ablations."""
    import torch

    rid = run_id(name or kind, cfg)
    print(f"\n== {rid} ({note or kind})", flush=True)
    fit = [graphs[d] for d in FIT_DAYS]
    if shuffle_seed is not None:
        fit = gnn.shuffled_graphs(fit, seed=shuffle_seed)
    check = graphs[CHECK_DAY]
    torch.cuda.empty_cache()
    log = (lambda r: print(f"  epoch {r['epoch']:3d} loss {r['loss']:.4f} Sep 6 PR-AUC {r['check_pr_auc']:.4f}", flush=True)
           if r["epoch"] % 10 == 0 or r["epoch"] < 4 else None)
    try:
        if kind == "untrained":
            result = _untrained(cfg, fit)
        elif epochs is not None:
            result = gnn.train(fit, cfg, epochs=epochs, device="cuda", log=log)
        else:
            result = gnn.train(fit, cfg, check_graph=check, device="cuda", log=log, **train_args)
    except torch.OutOfMemoryError:
        raise SystemExit(f"STOP: {rid} needs more than {FIT_LINE_MIB} MiB (hard stop: ask Zayyan)")
    scores = train_args.get("scorer", gnn.score)(result.model, check, cfg, device="cuda")
    fit_seeds = pd.concat([gnn.seed_frame(g) for g in fit], ignore_index=True)
    report = gnn.holdout_report(fit_seeds, gnn.seed_frame(check), scores)
    st = cfg["stability"]
    losses = [h["loss"] for h in result.history] or [1.0]  # untrained: no loss, only the scores are checked
    stable, why = gnn.stability(losses, scores, st["max_abs_score"], st["diverge_ratio"])
    m, t = cfg["model"], cfg["train"]
    row = {"run_id": rid, "kind": kind, "note": note, "written_on": str(date.today()),
           "git_commit": git("rev-parse", "--short", "HEAD"),
           "uncommitted_code": bool(git("status", "--porcelain", "--", "src", "scripts", "configs")),
           "config_sha256": gnn.training_checksum(cfg), **checks, "seed": t["seed"], "path": cfg["path"]["main"],
           "hidden": m["hidden"], "layers": m["layers"], "aggr": m["aggr"], "norm": m["norm"], "lr": t["lr"],
           "precision": t["precision"],
           "fanout": "all" if cfg["path"]["main"] == "full" else "x".join(map(str, gnn.fanout(cfg))),
           "pos_weight": result.pos_weight, "best_epoch": result.best_epoch, "epochs_run": result.epochs_run,
           "seconds": round(result.seconds, 1), "peak_mib": round(result.peak_mib, 1),
           "fit_rows": len(fit_seeds), "fit_positives": int(fit_seeds["label"].sum()),
           **{k: report[k] for k in ("check_rows", "positives", "base_rate", "known_positives", "new_positives",
                                     "pr_auc", "pr_auc_low", "pr_auc_high", "pr_auc_new", "max_abs_score")},
           "stable": stable, "unstable_reason": why}
    if result.peak_mib > FIT_LINE_MIB:
        raise SystemExit(f"STOP: {rid} peaked at {result.peak_mib:.0f} MiB, above the {FIT_LINE_MIB} MiB line")
    gnn.append_run(csv, row)
    RUNS_DIR.mkdir(exist_ok=True)
    (RUNS_DIR / f"{rid}.json").write_text(json.dumps({"row": row, "config": cfg, "history": result.history},
                                                     indent=1, default=float) + "\n", encoding="utf-8")
    print(f"  -> best epoch {result.best_epoch} of {result.epochs_run}, Sep 6 PR-AUC {report['pr_auc']:.4f} "
          f"({report['pr_auc_low']:.4f}-{report['pr_auc_high']:.4f}), new accounts {report['pr_auc_new']:.4f}, "
          f"base rate {report['base_rate']:.4f}, {result.seconds:.0f} s, peak {result.peak_mib:.0f} MiB, "
          f"{'stable' if stable else 'UNSTABLE: ' + why}", flush=True)
    stops = stop_reasons(report, kind)
    if stops:
        raise SystemExit("STOP (hard stop, ask Zayyan): " + "; ".join(stops))
    return row


def main_path(cfg: dict) -> str:
    if cfg["path"]["main"] not in gnn.PATHS:
        raise SystemExit("run the path step first and write its answer into configs/gnn.toml")
    return cfg["path"]["main"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["path", "shuffled", "untrained", "seeds", "grid"])
    args = parser.parse_args()
    cfg = gnn.load_config(CONFIG)
    if args.step != "path":
        main_path(cfg)
    graphs, checks = load_graphs()
    setup_gpu()

    if args.step == "path":
        rows = {p: one_run("path", gnn.with_settings(cfg, path=p), graphs, checks, note="D3 path rule") for p in gnn.PATHS}
        answer = gnn.path_rule(rows["full"], rows["sampled"])
        print(f"\nD3 path rule: full {rows['full']['pr_auc']:.4f}, sampled {rows['sampled']['pr_auc']:.4f} "
              f"(sampled 95% range {rows['sampled']['pr_auc_low']:.4f}-{rows['sampled']['pr_auc_high']:.4f}) -> {answer}")
    elif args.step == "shuffled":
        epochs = fixed_epochs(RUNS_CSV)
        for s in SEEDS:
            one_run("shuffled-fixed", gnn.with_settings(cfg, seed=s), graphs, checks, shuffle_seed=s, epochs=epochs,
                    note=f"D11 labels shuffled with seed {s}; fixed {epochs} epochs, scored once (Zayyan, 2026-12-19)")
    elif args.step == "untrained":
        for s in UNTRAINED_SEEDS:
            one_run("untrained", gnn.with_settings(cfg, seed=s), graphs, checks,
                    note="random weights, never trained, no label used (diagnosis of the D11 hard stop)")
    elif args.step == "seeds":
        for s in SEEDS:
            one_run("seeds", gnn.with_settings(cfg, seed=s), graphs, checks, note="D8 seed noise")
    elif args.step == "grid":
        for setting in GRID:
            path = grid_path(setting, cfg["path"]["main"])
            note = "D5 grid" + (" (D6: sampled, too big for the full batch)" if path != cfg["path"]["main"] else "")
            one_run("grid", gnn.with_settings(cfg, path=path, **setting), graphs, checks, note=note)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
