"""Why is the GNN weak on Sep 5 and noisy between seeds? HI-Small development days only; chooses nothing.

Written 2026-12-22, after step 6. Idea 1: Sep 1-2 hold a start-up burst (1.11M and 0.75M transfers, then 0.21M at the
weekend and 0.48M on weekdays). The 3-day history of Sep 3-4 is full of it and Sep 5 is the first day without it.
Idea 2: training stops at a constant learning rate, so the last weights are a random point of a noisy path.
Every variant is setting G4 with ONE change:
  base        nothing changed, but also scored after each of the last 5 epochs (noise inside one run)
  no_history  the inputs that look back before the day are set to their average (0) on every day
  today_only  no_history, and the graph holds the transfers of the day itself only
  smooth      learning rate falls to 0 along a half cosine, and the scored weights are a running average (EMA 0.999)
docs/results/release2_gnn_shift.csv

  python scripts/diagnose_gnn_shift.py            (GPU: quit Ollama first)
"""

import copy
import math
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

import release2_gnn as rg  # noqa: E402
from mulewatch import db, features, folds, gnn, gnn_dev, gpu_guard, graph, sampling, trees  # noqa: E402

dev = rg.dev
OUT = dev.ROOT / "docs" / "results" / "release2_gnn_shift.csv"
HISTORY = [c for c in features.FEATURES if c.startswith("prev_") or c.endswith("_3d") or c.startswith("new_partner")]
# Every column the feature SQL builds from the 2 days before (tests/test_lookback.py). "no_history", run on Sep 5-6
# first, missed two of them (match_gap_minutes, max_shared_middles_in). The rule is judged on "no_lookback".
LOOKBACK = [*HISTORY, "match_gap_minutes", "max_shared_middles_in"]
VARIANTS = ("base", "no_history", "today_only", "smooth", "no_lookback")
# One list per day, run one after the other. Sep 7-8 decide, so they need "no_lookback" only (base is logged in step 6).
JOBS = [[("no_lookback", s, d) for s in (0, 1, 2)] for d in ("2022-09-07", "2022-09-08")]
JOBS += [[(v, s, d) for v in VARIANTS for s in (0, 1, 2)] for d in ("2022-09-05", "2022-09-06")]


def graphs(f: folds.Fold, n_nodes: int, variant: str):
    fit, check = gnn_dev.graphs(f, n_nodes)
    if variant not in ("no_history", "today_only", "no_lookback"):
        return fit, check
    cols = [i for i, c in enumerate(graph.NODE_INPUTS) if c.removesuffix("_empty") in (LOOKBACK if variant == "no_lookback" else HISTORY)]
    for g in (*fit, check):
        g.data[sampling.NODE].x[:, cols] = 0.0
        if variant == "today_only":
            start = graph.day_index(g.day) * graph.DAY_MINUTES
            for et in sampling.EDGE_TYPES:
                e = g.data[et]
                keep = e.edge_time >= start
                e.edge_index, e.edge_attr, e.edge_time = e.edge_index[:, keep], e.edge_attr[keep], e.edge_time[keep]
    return fit, check


def train(fit, cfg, epochs: int, weight: float, smooth: bool, probe):
    """The release 2 loop (gnn.train) with an optional cosine schedule and weight average. probe(net, epoch) scores."""
    import torch

    dev_ = torch.device("cuda")
    net = gnn_dev.build_model(cfg).to(dev_)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])
    scaler, seed = torch.amp.GradScaler("cuda"), cfg["train"]["seed"]
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, device=dev_))
    steps = epochs * sum(math.ceil(len(g.seed_index) / cfg["path"]["batch_size"]) for g in fit)
    ema, step = copy.deepcopy(net).eval() if smooth else None, 0
    for epoch in range(1, epochs + 1):
        net.train()
        for i in gnn.day_order(len(fit), seed, epoch):
            for b in gnn._batches(fit[i], cfg, seed=gnn._batch_seed(seed, epoch, i), shuffle=True):
                b = gnn._to(b, dev_)
                if smooth:
                    for group in opt.param_groups:
                        group["lr"] = cfg["train"]["lr"] * 0.5 * (1 + math.cos(math.pi * step / steps))
                with torch.autocast("cuda", dtype=torch.float16):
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
                        for a, p in zip(ema.parameters(), net.parameters()):
                            a.lerp_(p, 1 - decay)
        probe(ema or net, epoch)
    if step != steps:
        raise RuntimeError(f"{step} steps, planned {steps}")


def work(worker: int) -> None:
    import torch

    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.cuda.set_per_process_memory_fraction(rg.LIMIT_MIB / (torch.cuda.get_device_properties(0).total_memory / 2**20))
    n_nodes = int(db.connect(dev.ROOT / "data" / "mulewatch.duckdb", read_only=True).execute("SELECT count(*) FROM accounts").fetchone()[0])
    base, s = gnn.load_config(dev.ROOT / "configs" / "gnn.toml"), rg.SETTINGS["G4"]
    f, held, made = None, None, None
    for variant, seed, day in JOBS[worker]:
        done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["variant", "seed", "day"])
        if ((done.variant == variant) & (done.seed == seed) & (done.day == day)).any():
            continue
        f = f or dev.load(day, edges=True)
        if held != variant:
            made, held = None, variant
            made = graphs(f, n_nodes, variant)
        fit, check = made
        cfg, start = gnn_dev.config(base, s, seed), time.time()
        weight = trees.positive_weight(pd.concat([gnn.seed_frame(g) for g in fit])["label"], s["weight"])
        rows = []

        def probe(net, epoch):
            if epoch == s["epochs"] or (variant == "base" and epoch > s["epochs"] - 5):
                m = folds.measure(f.check_truth(), gnn_dev.score(net, check, cfg), draws=0)
                rows.append({"variant": variant, "seed": seed, "day": day, "epoch": epoch, "pr_auc": m["pr_auc"],
                             "recall_50_per_10k": m["recall_50_per_10k"], **dev.STATE})
        train(fit, cfg, s["epochs"], weight, variant == "smooth", probe)
        with dev.one_writer():
            old = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame()
            pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(OUT, index=False, float_format="%.6g", lineterminator="\n")
        print(variant, seed, day, [round(r["pr_auc"], 4) for r in rows], f"{time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        sys.exit(work(int(sys.argv[1])))
    dev.require_logged()
    print(f"GPU free: {gpu_guard.check_now()} MiB", flush=True)
    sys.exit(int(any([subprocess.run([sys.executable, __file__, str(i)]).returncode for i in range(len(JOBS))])))  # one at a time
