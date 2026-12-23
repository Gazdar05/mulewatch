"""HI-Medium: the GNN recipe, learned on Sep 3-8 (docs/hi_medium_recipe.md). Never reads Sep 12-16. Quit Ollama first.

  python scripts/hi_medium_gnn.py check-small   this code on HI-Small must give the logged step 6 scores
  python scripts/hi_medium_gnn.py build         one graph file per day, Sep 3-11 (set-up days without labels)
  python scripts/hi_medium_gnn.py fit [SEED]    3 seeds, scored after 10, 20 and 40 epochs; one seed per process keeps memory low
  python scripts/hi_medium_gnn.py shuffled      3 runs on labels in random order at the chosen length, checked on Sep 11
A stopped fit continues from its last finished epoch, with the same batches.
"""

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import hi_medium_trees as hm  # noqa: E402
from mulewatch import db, features, folds, gnn, gnn_dev, gpu_guard, graph, metrics, sampling, setup_days, trees  # noqa: E402

PLAN, SEEDS, SHUFFLES, LIMIT_MIB, AHEAD = hm.PLAN, (0, 1, 2), 3, 6500, 4
LENGTHS = (10, 20, 40)
G4 = hm.CFG["gnn"]["common"] | hm.CFG["gnn"]["settings"]["G4"]
GRAPHS = hm.DATA / "graphs"
NEW_BANK = ("bank_size_bin",)  # a bank first seen after Sep 2 has no size: the average, like other empty values
LEARN, SETUP = PLAN.days("learn"), PLAN.days("setup")


def config(seed: int) -> dict:
    return gnn_dev.config(gnn.load_config(hm.ROOT / "configs" / "gnn.toml"), G4, seed)


def gpu() -> None:
    import torch

    print(f"GPU free: {gpu_guard.check_now()} MiB", flush=True)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.utils.deterministic.fill_uninitialized_memory = False  # time only: check-small gives the same scores
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_per_process_memory_fraction(LIMIT_MIB / (torch.cuda.get_device_properties(0).total_memory / 2**20))


def day_edges(con, day: str) -> pd.DataFrame:
    """One day's own transfers. Sep 1-2 are history: no scored day, so they come from the database, without labels."""
    if day not in ("2022-09-01", "2022-09-02"):
        e = hm.read("edges", day)
    else:
        con.execute(f"CREATE OR REPLACE TEMP VIEW part_rows AS SELECT row_id FROM transactions WHERE ts >= TIMESTAMP '{day}' "
                    f"AND ts < TIMESTAMP '{day}' + INTERVAL 1 DAY")
        e = db.run(con, "graph_edges")
    return e.astype({"payment_format": "category"})


def build() -> None:
    con = db.connect(hm.ROOT / "data" / "hi_medium.duckdb", read_only=True)
    con.execute("SET memory_limit = '2GB'")
    con.execute(f"SET temp_directory = '{(hm.DATA / 'spill').as_posix()}'")
    n_nodes, hubs = int(con.execute("SELECT count(*) FROM accounts").fetchone()[0]), hm.hub_ids()
    keep = {d: ~hm.read("truth", d, ["node_id"])["node_id"].isin(hubs).to_numpy() for d in LEARN}
    scaling = gnn_dev.scaling_by_column(lambda c: np.concatenate([hm.read("rows", d, [c])[c].to_numpy("float64")[keep[d]] for d in LEARN]))
    print(f"scaling from {scaling['rows']:,} learning rows; {n_nodes:,} accounts", flush=True)
    disk = gnn_dev.DiskGraphs(GRAPHS, LEARN + SETUP)
    for day in LEARN + SETUP:
        t = time.time()
        window = [str(d.date()) for d in pd.date_range(end=day, periods=graph.WINDOW)]
        edges = pd.concat([day_edges(con, d) for d in window], ignore_index=True)
        edges["payment_format"] = edges["payment_format"].astype(str)
        rows = hm.read("rows", day, ["node_id", "day", *features.FEATURES])
        if day in LEARN:
            truth = hm.read("truth", day, ["node_id", "label"])
            seeds = truth[keep[day]].assign(day=pd.Timestamp(day))
        else:
            seeds = rows[["node_id", "day"]]  # set-up days: every active account, and no label goes in
        g = sampling.day_graph(edges, rows, scaling, day, seeds, n_nodes=n_nodes, hubs=hubs if day in LEARN else (),
                               may_be_empty=NEW_BANK)
        if (g.y is None) != (day in SETUP):
            raise ValueError(f"{day}: labels in the wrong place")
        disk.save(g)
        new = int(rows["bank_size_bin"].isna().sum())
        print(day, f"{new} accounts of a new bank, {len(edges):,} transfers, {len(g.seed_index):,} accounts to learn from or score, {time.time() - t:.0f}s", flush=True)
        del edges, rows, g


def labels_of(disk) -> list[np.ndarray]:
    return [disk[i].y.numpy().copy() for i in range(len(disk))]


def fit(seeds=SEEDS) -> None:
    gpu()
    import torch

    learn, setup = gnn_dev.DiskGraphs(GRAPHS, LEARN), gnn_dev.DiskGraphs(GRAPHS, SETUP)
    weight = trees.positive_weight(np.concatenate(labels_of(learn)), G4["weight"])
    truths = {d: hm.day_truth(d) for d in SETUP}
    print(f"weight {weight:.2f}", flush=True)
    for seed in seeds:
        cfg, start = config(seed), time.time()
        seen = pd.read_csv(hm.RUNS)
        done = set(map(tuple, seen[(seen["recipe"] == "gnn") & (seen["seed"] == seed)][["length", "day"]].to_numpy()))
        if len(done) == len(LENGTHS) * len(SETUP):
            continue
        torch.cuda.reset_peak_memory_stats()

        def after(net, epoch):
            print(f"seed {seed} epoch {epoch} {time.time() - start:.0f}s", flush=True)
            if epoch not in LENGTHS:
                return
            gnn.save_model(net, cfg, hm.MODELS / f"gnn-{epoch}-s{seed}.pt")
            for i, d in enumerate(SETUP):
                if (epoch, d) in done:
                    continue
                scores = gnn_dev.score(net, setup[i], cfg)
                db.connect(":memory:").from_df(scores).write_parquet(str(hm.DATA / f"scores_gnn-{epoch}-s{seed}-{d}.parquet"))
                m = folds.measure(truths[d], scores, draws=0)
                hm.add_run({"recipe": "gnn", "length": epoch, "seed": seed, "day": d} | m)
                print("  ", d, round(m["pr_auc"], 4), flush=True)
                if m["pr_auc"] > hm.CFG["stop"]["leak_pr_auc"]:
                    sys.exit(f"STOP: gnn scores {m['pr_auc']:.4f} on {d}")
            setup.let_go()

        gnn_dev.fit_epochs(learn, LEARN, cfg, max(LENGTHS), weight, PLAN.learned_before, after, state_path=hm.DATA / f"state_gnn-s{seed}.pt", ahead_by=AHEAD)
        print(f"seed {seed} done, GPU peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)


def shuffled() -> None:
    gpu()
    runs = pd.read_csv(hm.RUNS).query("recipe == 'gnn'")
    length, day, path = setup_days.choose_length(runs), SETUP[-1], hm.RES / "hi_medium_shuffled_gnn.csv"
    learn, check, y = gnn_dev.DiskGraphs(GRAPHS, LEARN), gnn_dev.DiskGraphs(GRAPHS, [SETUP[-1]]), hm.day_truth(SETUP[-1])["label"].to_numpy()
    real = labels_of(learn)
    weight, done = trees.positive_weight(np.concatenate(real), G4["weight"]), set(pd.read_csv(path)["seed"]) if path.exists() else set()
    for seed in (s for s in range(SHUFFLES) if s not in done):
        cfg, kept, state = config(seed), {}, hm.DATA / f"state_gnn-shuffled-s{seed}.pt"
        gnn_dev.fit_epochs(learn, LEARN, cfg, length, weight, PLAN.learned_before, lambda net, e: (kept.update(net=net), print(f"shuffled {seed} epoch {e}", flush=True)),
                           state_path=state, shuffled_labels=gnn.shuffled_label_arrays(real, seed), ahead_by=AHEAD)
        net = kept["net"] if "net" in kept else gnn_dev.net_from_state(state, cfg)  # stopped after the last epoch, before scoring
        score = metrics.pr_auc(y, gnn_dev.score(net, check[0], cfg)["score"].to_numpy())
        hm.add_run({"recipe": "gnn", "length": length, "seed": seed, "day": day, "pr_auc": score, "base_rate": y.mean()}, path)
    print(gnn_dev.shuffled_verdict(runs.query("length == @length and day == @day")["pr_auc"].min(), pd.read_csv(path)["pr_auc"], y.mean(),
                                   hm.CFG["shuffled"]["max_mean_times_base"]))


def check_small() -> int:
    """Disk graphs, scaling by column and batches made ahead, on HI-Small Sep 5 and 6: same batches, same logged score."""
    gpu()
    import release2_dev as dev

    n_nodes = int(db.connect(hm.ROOT / "data" / "mulewatch.duckdb", read_only=True).execute("SELECT count(*) FROM accounts").fetchone()[0])
    log, cfg, ok = pd.read_csv(dev.RUNS), config(0), True
    for day in ("2022-09-05", "2022-09-06"):
        f, t = dev.load(day, edges=True), time.time()
        old, check = gnn_dev.graphs(f, n_nodes)
        learn = f.learn_rows()
        scaling = gnn_dev.scaling_by_column(lambda c: learn[c].to_numpy())
        disk = gnn_dev.DiskGraphs(hm.ROOT / "data" / "release2_check" / "graphs", [g.day for g in old])
        for g in old:
            own = learn[learn["day"] == g.day]
            disk.save(sampling.day_graph(f.edges, f.rows[["node_id", "day", *features.FEATURES]], scaling, g.day, own[["node_id", "day", "label"]], n_nodes=n_nodes, hubs=f.hubs))
        prints = [[sampling.batch_fingerprint(b) for b in gnn_dev.ahead(gnn._batches(disk[i], cfg, seed=7, shuffle=True), AHEAD)] for i in range(len(old))]
        same = prints == [[sampling.batch_fingerprint(b) for b in gnn._batches(g, cfg, seed=7, shuffle=True)] for g in old]
        kept, weight = {}, trees.positive_weight(learn["label"], G4["weight"])
        t = time.time()
        gnn_dev.fit_epochs(disk, disk.days, cfg, G4["epochs"], weight, f.day, lambda net, e: kept.update(net=net), ahead_by=AHEAD)
        got = folds.measure(f.check_truth(), gnn_dev.score(kept["net"], check, cfg), draws=0)["pr_auc"]
        want = log.query("recipe == 'gnn' and setting == 'G4' and seed == 0 and day == @day")["pr_auc"].iloc[0]
        ok &= same and abs(got - want) < 1e-6
        print(day, "same batches:", same, f"score {got:.6f}, logged {want:.6f}, {time.time() - t:.0f}s", flush=True)
    print("SAME" if ok else "DIFFERENT")
    return int(not ok)


if __name__ == "__main__":
    todo = {"check-small": check_small, "build": build, "fit": fit, "shuffled": shuffled}
    if len(sys.argv) == 3 and sys.argv[1] == "fit" and sys.argv[2] in map(str, SEEDS):
        sys.exit(fit((int(sys.argv[2]),)))
    if len(sys.argv) != 2 or sys.argv[1] not in todo:
        sys.exit(__doc__)
    sys.exit(todo[sys.argv[1]]())
