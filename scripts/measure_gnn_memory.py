"""Day 11: measure GNN GPU memory on RANDOM graphs of the real size (no data read).

Each setting runs in its own Python process, so one failure cannot affect the
next. Running out of GPU memory is recorded as a result ("oom"), and so is any
other crash ("error") or a refusal by the GPU guard ("gpu_busy").

The model is a GIN layer with edge features (PyG GINEConv), the kind planned
for Days 14-15. "directions = 2" adds every edge reversed, with its own layer
weights, as Multi-GNN style models do. Sizes: 515,088 nodes and the edge
counts of the Sep 1-6 (learning), Sep 1-8 and Sep 1-10 graphs
(src/mulewatch/gnn_memory.py).

Settings (48):
  full batch, one training step, Sep 1-6: hidden 32/64/128 x layers 2/3 x fp32/amp x directions 1/2
  full batch, scoring only (no gradients), Sep 1-8 and Sep 1-10: hidden 64/128 x layers 2/3 x fp32/amp, directions 2
  sampled, 3 training steps of 2,048 seed nodes, 25 neighbours a layer, Sep 1-6: hidden 64/128 x layers 2/3 x fp32/amp, directions 2

Outputs: docs/results/gnn_memory.csv and docs/gnn_memory.md
Run:  .venv/Scripts/python -I scripts/measure_gnn_memory.py
"""

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mulewatch import gnn_memory  # noqa: E402

CSV_OUT = ROOT / "docs" / "results" / "gnn_memory.csv"
MD_OUT = ROOT / "docs" / "gnn_memory.md"
NODE_FEATURES, EDGE_FEATURES = 40, 16
BATCH, FANOUT, SAMPLED_STEPS = 2048, 25, 3
CHILD_TIMEOUT_S = 900


def settings() -> list[dict]:
    grid = []
    for h in (32, 64, 128):
        for layers in (2, 3):
            for precision in ("fp32", "amp"):
                for directions in (1, 2):
                    grid.append(dict(mode="full", train=True, graph="sep1-6", hidden=h,
                                     layers=layers, precision=precision, directions=directions))
    for graph in ("sep1-8", "sep1-10"):
        for h in (64, 128):
            for layers in (2, 3):
                for precision in ("fp32", "amp"):
                    grid.append(dict(mode="full", train=False, graph=graph, hidden=h,
                                     layers=layers, precision=precision, directions=2))
    for h in (64, 128):
        for layers in (2, 3):
            for precision in ("fp32", "amp"):
                grid.append(dict(mode="sampled", train=True, graph="sep1-6", hidden=h,
                                 layers=layers, precision=precision, directions=2))
    return grid


def real_settings() -> list[dict]:
    """Day 12: the real graph (docs/graph_definition.md). Targets are zeros: no label is read."""
    grid = []
    for day, window in (("2022-09-03", 3), ("2022-09-06", 6)):  # largest 3-day window; growing graph
        for h in (64, 128):
            for layers in (2, 3):
                for precision in ("fp32", "amp"):
                    grid.append(dict(source="real", mode="full", train=True, day=day, window=window,
                                     hidden=h, layers=layers, precision=precision, directions=2))
    for h in (64, 128):
        for fanout in ((25, 25), (10, 10, 10)):
            for precision in ("fp32", "amp"):
                grid.append(dict(source="real", mode="sampled", train=True, day="2022-09-03", window=3,
                                 hidden=h, layers=len(fanout), precision=precision, directions=2,
                                 fanout=list(fanout)))
    return grid


def name(s: dict) -> str:
    if s.get("source") == "real":
        extra = "-f" + "x".join(map(str, s["fanout"])) if s["mode"] == "sampled" else ""
        return (f"real-{s['mode']}-{s['day'][5:]}-w{s['window']}-h{s['hidden']}-l{s['layers']}"
                f"-{s['precision']}{extra}")
    task = "train" if s["train"] else "score"
    return f"{s['mode']}-{task}-{s['graph']}-h{s['hidden']}-l{s['layers']}-{s['precision']}-d{s['directions']}"


def read_child(stdout: str, returncode: int) -> dict:
    for line in reversed(stdout.splitlines()):
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT "):])
    tail = [line for line in stdout.strip().splitlines() if line.strip()][-3:]
    return {"status": "error", "detail": f"exit {returncode}: " + " | ".join(tail)}


# ---------------------------------------------------------------- child side

def _child(s: dict) -> dict:
    from mulewatch import gpu_guard

    try:
        free_before = gpu_guard.check_now()
    except gpu_guard.GpuBusy as err:
        return {"status": "gpu_busy", "detail": str(err)}

    import torch
    from torch_geometric.data import Data
    from torch_geometric.nn import GINEConv

    torch.manual_seed(0)
    dev = torch.device("cuda")
    if s.get("source") == "real":
        x, edge_index, edge_attr, seeds = _real_inputs(s, torch)
        n, e = x.shape[0], edge_index.shape[1]
    else:
        n, e = gnn_memory.NODES, gnn_memory.EDGES[s["graph"]]
        x, seeds = torch.randn(n, NODE_FEATURES), None
        edge_index = torch.randint(0, n, (2, e))
        edge_attr = torch.randn(e, EDGE_FEATURES)
    nf, ef = x.shape[1], edge_attr.shape[1]
    edge_dir = torch.zeros(e, dtype=torch.long)
    if s["directions"] == 2:
        edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
        edge_attr = torch.cat([edge_attr, edge_attr])
        edge_dir = torch.cat([edge_dir, torch.ones(e, dtype=torch.long)])
    y = torch.zeros(n) if seeds is not None else (torch.rand(n) < 0.004).float()  # real: no labels read
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, edge_dir=edge_dir, y=y)

    h = s["hidden"]

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = torch.nn.Linear(nf, h)
            self.convs = torch.nn.ModuleList()
            for _ in range(s["layers"]):
                per_dir = torch.nn.ModuleList()
                for _ in range(s["directions"]):
                    mlp = torch.nn.Sequential(torch.nn.Linear(h, h), torch.nn.ReLU(), torch.nn.Linear(h, h))
                    per_dir.append(GINEConv(mlp, edge_dim=ef))
                self.convs.append(per_dir)
            self.out = torch.nn.Linear(h, 1)

        def forward(self, x, edge_index, edge_attr, edge_dir):
            z = self.inp(x)
            for per_dir in self.convs:
                total = 0
                for d, conv in enumerate(per_dir):
                    keep = edge_dir == d
                    total = total + conv(z, edge_index[:, keep], edge_attr[keep])
                z = torch.relu(total)
            return self.out(z).squeeze(-1)

    model = Net().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=s["precision"] == "amp")
    loss_fn = torch.nn.BCEWithLogitsLoss()

    def step(batch, seeds=None):
        batch = batch.to(dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=s["precision"] == "amp"):
            logits = model(batch.x, batch.edge_index, batch.edge_attr, batch.edge_dir)
            if seeds is not None:
                logits, target = logits[:seeds], batch.y[:seeds]
            else:
                target = batch.y
            loss = loss_fn(logits.float(), target)
        if s["train"]:
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    try:
        if s["mode"] == "full":
            if s["train"]:
                step(data)
            else:
                with torch.no_grad():
                    step(data)
        else:
            from torch_geometric.loader import NeighborLoader

            pool = seeds if seeds is not None else torch.arange(n)
            pick = pool[torch.randperm(len(pool))[: BATCH * SAMPLED_STEPS]]
            loader = NeighborLoader(data, num_neighbors=s.get("fanout", [FANOUT] * s["layers"]), batch_size=BATCH,
                                    input_nodes=pick, shuffle=False)
            for batch in loader:
                step(batch, seeds=batch.batch_size)
        torch.cuda.synchronize()
        status = "ok"
    except torch.OutOfMemoryError:
        status = "oom"
    return {
        "status": status,
        "peak_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
        "free_before_mib": free_before,
        "seconds": round(time.perf_counter() - start, 2),
        "edges": int(e), "seeds": None if seeds is None else int(len(seeds)),
    }


def _real_inputs(s: dict, torch):
    """The real day-D graph: saved TRAIN edges and features, TRAIN scaling. No label is read.

    Seeds are the day's active accounts without hubs (the tree's learning rows of that day);
    is_hub is used only to leave hubs out of the seeds, as everywhere else.
    """
    import json

    from mulewatch import db, features, graph

    con = db.connect(ROOT / "data" / "mulewatch.duckdb", read_only=True)
    n = int(con.execute("SELECT count(*) FROM accounts").fetchone()[0])
    hubs = set(con.execute("SELECT node_id FROM accounts WHERE is_hub").df()["node_id"])
    edges = db.open_parquet({"edges": ROOT / "data" / "graph" / "edges_train.parquet"}).execute(
        "SELECT * FROM edges ORDER BY t, row_id").df()
    rows = features.load_features("train", features_dir=ROOT / "data" / "features",
                                  manifest_path=ROOT / "docs" / "feature_manifest.json", short_history=True)
    rows = rows[rows["day"] == pd.Timestamp(s["day"])]
    transforms = json.loads((ROOT / "docs" / "graph_manifest.json").read_text(encoding="utf-8"))["scaling"]
    seeds = rows.loc[~rows["node_id"].isin(hubs), ["node_id", "day"]]
    a = graph.day_arrays(edges, rows, transforms, s["day"], seeds, n_nodes=n, window=s["window"])
    t = {k: torch.from_numpy(np.array(v)) for k, v in a.items() if v is not None}
    return t["x"], t["edge_index"], t["edge_attr"], t["seed_index"]


# --------------------------------------------------------------- parent side

def estimate_mib(s: dict) -> float | None:
    if s["mode"] != "full" or not s["train"]:
        return None  # the arithmetic covers one full-batch training step only
    est = gnn_memory.estimate(nodes=gnn_memory.NODES, edges=gnn_memory.EDGES[s["graph"]],
                              hidden=s["hidden"], layers=s["layers"],
                              directions=s["directions"], precision=s["precision"])
    return round(est["total"] / 2**20, 1)


REAL_CSV_OUT = ROOT / "docs" / "results" / "gnn_memory_real.csv"
FIELDS = ["setting", "mode", "task", "graph", "edges", "hidden", "layers", "precision", "directions",
          "status", "peak_mib", "reserved_mib", "free_before_mib", "estimate_mib", "seconds", "seeds", "detail"]


def run_all(only: str | None = None, real: bool = False) -> list[dict]:
    rows = []
    for s in (real_settings() if real else settings()):
        if only and name(s) != only:
            continue
        proc = subprocess.run([sys.executable, "-I", __file__, "--child", json.dumps(s)],
                              capture_output=True, text=True, timeout=CHILD_TIMEOUT_S)
        got = read_child(proc.stdout + proc.stderr, proc.returncode)
        row = {"setting": name(s), "mode": s["mode"], "task": "train" if s["train"] else "score",
               "graph": s.get("graph") or f"{s['day']} window {s['window']}",
               "edges": gnn_memory.EDGES.get(s.get("graph")), "hidden": s["hidden"],
               "layers": s["layers"], "precision": s["precision"], "directions": s["directions"],
               "estimate_mib": None if real else estimate_mib(s), **got}
        rows.append(row)
        print(row["setting"], row["status"], row.get("peak_mib"), flush=True)
    return rows


def render(rows: list[dict]) -> str:
    lines = [
        "# GNN memory on this GPU (Day 11)",
        "",
        "Measured by `scripts/measure_gnn_memory.py` on random graphs of the real size",
        f"({gnn_memory.NODES:,} nodes; no data read). One process per setting. `peak` is the most",
        "memory PyTorch allocated; `reserved` adds its cache. The CUDA context itself (a few hundred MiB)",
        "is in neither. `estimate` is the rough arithmetic of src/mulewatch/gnn_memory.py (full-batch",
        "training only). Sampled: 3 steps of 2,048 seed nodes, 25 neighbours a layer.",
        "",
        "| Setting | Status | Peak MiB | Reserved MiB | Estimate MiB | Free before | Seconds |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['setting']} | {r['status']} | {r.get('peak_mib', '')} | {r.get('reserved_mib', '')} "
                     f"| {r.get('estimate_mib') or ''} | {r.get('free_before_mib', '')} | {r.get('seconds', '')} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--child")
    parser.add_argument("--only")
    parser.add_argument("--real", action="store_true", help="Day 12: the real Sep 1-6 graph, no labels read")
    args = parser.parse_args()
    if args.child:
        print("RESULT " + json.dumps(_child(json.loads(args.child))), flush=True)
        return 0
    rows = run_all(args.only, real=args.real)
    if args.only:
        return 0  # a single trial run writes nothing
    with (REAL_CSV_OUT if args.real else CSV_OUT).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    if args.real:
        print(render(rows))  # docs/gnn_memory.md keeps its hand-written notes; the real table is added by hand
    else:
        MD_OUT.write_text(render(rows), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
