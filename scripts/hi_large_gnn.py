"""HI-Large development with the GNN (row 3 of docs/hi_large_recipe.md): G4, 20 epochs, the tree's learning days. Quit Ollama first.

  python scripts/hi_large_gnn.py build WEEK        graph files for one week's model (WEEK: 1, 2, 3 for the confirming week, or final: until Sep 18, nothing scored)
  python scripts/hi_large_gnn.py fit WEEK SEED     one seed per process; a stopped run continues with the same batches
  python scripts/hi_large_gnn.py average           average of tree and GNN against each alone, Aug 29 - Sep 11
  python scripts/hi_large_gnn.py confirm           the same on Sep 12-18, once
  python scripts/hi_large_gnn.py tidy WEEK         delete that week's graph files (`build` makes them again)
"""

import os
import shutil
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd

import hi_large as hl
import hi_large_dev as dev
import hi_medium_gnn as hg
from mulewatch import blend, db, features, folds, gnn, gnn_dev, graph, large_dev, sampling, sealed, trees

EPOCHS, SEEDS = dev.CFG["gnn"]["epochs"], dev.CFG["gnn"]["seeds"]
WEEKS = {"1": large_dev.span(*dev.CFG["days"]["choose"][0]), "2": large_dev.span(*dev.CFG["days"]["choose"][1]), "3": dev.CONFIRM, "final": []}
FINAL_UNTIL = dev.PLAN.learn[1]


def until_of(week: str) -> str:
    """Last learning day of the week's model: a delay of 7 days on the week's first morning. The sealed test starts 7 full days after Sep 18."""
    if week == "final":
        return FINAL_UNTIL
    return large_dev.learned_until(WEEKS[week][0], WEEKS[week], "weekly", dev.DELAY)


def name_of(week: str, length: int) -> str:
    return f"gnn-L{length}-{until_of(week)}"


def folder(week: str, length: int):
    return dev.OUT / f"graphs_{name_of(week, length)}"


def day_edges(con, day: str) -> pd.DataFrame:
    if day >= dev.FIRST:
        return dev.read("edges", day)
    con.execute(f"CREATE OR REPLACE TEMP VIEW part_rows AS SELECT row_id FROM transactions WHERE ts >= TIMESTAMP '{day}' "
                f"AND ts < TIMESTAMP '{day}' + INTERVAL 1 DAY")
    return db.run(con, "graph_edges")


def build(week: str) -> None:
    length = dev.choice("learning_days")
    learn, days, hubs = dev.window(until_of(week), length), WEEKS[week], large_dev.hubs_until(dev.busy(), until_of(week))
    con = db.connect(hl.DB, read_only=True)
    sealed.tune(con, dev.OUT / "spill", memory="2GB")
    n_nodes = int(con.execute("SELECT count(*) FROM accounts").fetchall()[0][0])
    keep = {d: ~dev.read("truth", d, ["node_id"])["node_id"].isin(hubs).to_numpy() for d in learn}
    scaling = gnn_dev.scaling_by_column(lambda c: np.concatenate([dev.read("rows", d, [c])[c].to_numpy("float64")[keep[d]] for d in learn]))
    print(f"{name_of(week, length)}: scaling from {scaling['rows']:,} rows of {learn[0]} to {learn[-1]}, {len(hubs)} hubs, {n_nodes:,} accounts", flush=True)
    disk = gnn_dev.DiskGraphs(folder(week, length), learn + days)
    for day in learn + days:
        if disk.path(day).exists():
            continue
        t = time.time()
        edges = pd.concat([day_edges(con, str(d.date())) for d in pd.date_range(end=day, periods=graph.WINDOW)], ignore_index=True)
        edges["payment_format"] = edges["payment_format"].astype(str)
        rows = dev.read("rows", day, ["node_id", "day", *features.FEATURES])
        if day in learn:
            truth = dev.read("truth", day, ["node_id", "label"])
            if truth["label"].isna().any():
                raise sealed.Sealed(f"{day} has empty labels")
            seeds = truth[keep[day]].assign(day=pd.Timestamp(day))
        else:
            seeds = rows[["node_id", "day"]]  # scored days: every active account, and no label goes in
        g = sampling.day_graph(edges, rows, scaling, day, seeds, n_nodes=n_nodes, hubs=hubs if day in learn else (), may_be_empty=hg.NEW_BANK)
        if (g.y is None) != (day in days):
            raise ValueError(f"{day}: labels in the wrong place")
        disk.save(g)
        print(day, f"{len(edges):,} transfers, {len(g.seed_index):,} accounts, {time.time() - t:.0f}s", flush=True)
        del edges, rows, g


def fit(week: str, seed: int) -> None:
    hg.gpu()
    import torch

    length = dev.choice("learning_days")
    name, until, days, start = name_of(week, length), until_of(week), WEEKS[week], time.time()
    learn = gnn_dev.DiskGraphs(folder(week, length), dev.window(until, length))
    model, cfg = dev.MODELS / f"{name}-s{seed}.pt", hg.config(seed)
    if not model.exists():
        weight = trees.positive_weight(np.concatenate(hg.labels_of(learn)), hg.G4["weight"])
        state = dev.OUT / f"state_{name}-s{seed}.pt"
        gnn_dev.fit_epochs(learn, learn.days, cfg, EPOCHS, weight, str((pd.Timestamp(until) + pd.Timedelta(days=1)).date()),
                           lambda net, e: print(f"{name} seed {seed} epoch {e} {time.time() - start:.0f}s", flush=True),
                           state_path=state, ahead_by=hg.AHEAD, first=dev.FIRST)
        gnn.save_model(gnn_dev.net_from_state(state, cfg), cfg, model)
    learn.let_go()
    net = gnn_dev.net_from_state(dev.OUT / f"state_{name}-s{seed}.pt", cfg)
    disk = gnn_dev.DiskGraphs(folder(week, length), days)
    seen = dev.runs() if dev.RUNS.exists() else pd.DataFrame(columns=["model", "seed", "day"])
    logged = set(seen[(seen["model"] == name) & (seen["seed"] == seed)]["day"])
    for i, d in enumerate(days):
        if not dev.score_path(name, seed, d).exists():
            dev.save(gnn_dev.score(net, disk[i], cfg), dev.score_path(name, seed, d))
        if d not in logged:
            m = folds.measure(dev.tagged(d), dev.load(dev.score_path(name, seed, d)), draws=0)
            dev.add_run({"model": name, "learned_until": until, "length": length, "labels": "all", "seed": seed, "day": d} | m)
            print("  ", d, round(m["pr_auc"], 4), flush=True)
            if m["pr_auc"] > dev.CFG["rules"]["leak_pr_auc"]:
                sys.exit(f"STOP: {name} scores {m['pr_auc']:.4f} on {d}")
    print(f"{name} seed {seed} done in {time.time() - start:.0f}s, GPU peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)


def of_day(kind: str, length: int):
    """day -> the score tables of its week's model, one per seed."""
    def get(day):
        week = next(w for w, days in WEEKS.items() if day in days)
        name = name_of(week, length) if kind == "gnn" else dev.name_of(until_of(week), length)
        return [dev.load(dev.score_path(name, s, day)) for s in SEEDS]
    return get


def recipes(length: int) -> dict:
    """day -> score tables. The seeds of a single model are averaged into one list, exactly as inside the average."""
    tree, net = of_day("partner", length), of_day("gnn", length)
    return {"partner tree": lambda d: [blend.average({"tree": tree(d)})], "GNN": lambda d: [blend.average({"gnn": net(d)})],
            "average": lambda d: [blend.average({"tree": tree(d), "gnn": net(d)})],
            "one tree + one GNN": lambda d: [blend.average({"tree": [a], "gnn": [b]}) for a, b in zip(tree(d), net(d), strict=True)]}


def average(days: list[str], path) -> None:
    pairs = [("average", "partner tree"), ("average", "GNN"), ("GNN", "partner tree"), ("one tree + one GNN", "partner tree"), ("one tree + one GNN", "GNN")]
    dev.compare(recipes(dev.choice("learning_days")), days, pairs, path)


def tidy(week: str) -> None:
    f, missing = folder(week, dev.choice("learning_days")), [s for s in SEEDS if not (dev.MODELS / f"{name_of(week, dev.choice('learning_days'))}-s{s}.pt").exists()]
    if missing:
        sys.exit(f"STOP: seeds {missing} still need these graphs")
    if f.parent == dev.OUT and f.name.startswith("graphs_gnn-") and f.exists():
        shutil.rmtree(f)
        print("removed", f.name)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["build"] and len(a) == 2 and a[1] in WEEKS:
        build(a[1])
    elif a[:1] == ["fit"] and len(a) == 3 and a[1] in WEEKS and a[2] in map(str, SEEDS):
        fit(a[1], int(a[2]))
    elif a == ["average"]:
        average(dev.CHECK, dev.RES / "hi_large_average.csv")
    elif a == ["confirm"]:
        average(dev.CONFIRM, dev.RES / "hi_large_average_confirm.csv")
    elif a[:1] == ["tidy"] and len(a) == 2 and a[1] in WEEKS:
        tidy(a[1])
    else:
        sys.exit(__doc__)
