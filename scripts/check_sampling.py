"""Day 13 real-data checks for neighbour sampling, on TRAIN Sep 3-6 only (option 6a).

What it does (all read-only on data/, writes docs/results/sampling_checks.csv, totals only):
1. Hub numbers per 3-day window, and the hubs' partner sets per calendar day (the cause of the
   identical Sep 5 / Sep 6 counts).
2. Coverage of neighbour budgets 5/10/15/25 per direction, for non-hubs and hubs separately (5a).
3. S1/S2 on the real graphs: every full and sampled batch passes the time guard; the full graph and
   the first sampled batches are byte-identical when every later transfer is deleted; every seed
   is in exactly one batch. Seeds are each day's non-hub feature rows; their checksum must equal
   the Day 12 seed checksum (docs/graph_manifest.json). No label is read anywhere.
4. --gpu: memory and time of the full-batch path and the sampled path (probe GNN with random
   weights, dummy all-zero targets, width 64, 2 layers), behind the GPU guard.
Validation, test and stress are never read.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from mulewatch import db, features, graph, sampling  # noqa: E402

TRAIN_DAYS = ("2022-09-03", "2022-09-04", "2022-09-05", "2022-09-06")
OUT_CSV = ROOT / "docs" / "results" / "sampling_checks.csv"
GRAPH_MANIFEST = ROOT / "docs" / "graph_manifest.json"
SAVED = dict(features_dir=ROOT / "data" / "features", manifest_path=ROOT / "docs" / "feature_manifest.json")
BATCH = 2048
CHECK_FANOUT = (10, 10)  # for the S1/S2 passes only; not a choice of default
GPU_FANOUTS = ((10, 10), (25, 25))


# ---------------------------------------------------------------- 1. hub numbers

def hub_numbers(edges: pd.DataFrame, hubs: set, day) -> dict:
    """Per 3-day window: transfers, those touching a hub, degrees (non-self, both ways), seeds next to a hub.

    'Seeds' here = non-hub accounts with a transfer on day D (equal to the learning rows, checked in 3).
    """
    w = graph.window_edges(edges, day)
    k = graph.day_index(day)
    hub_src, hub_dst = w["src"].isin(hubs), w["dst"].isin(hubs)
    ns = w[w["self_transfer"] == 0]
    deg = pd.concat([ns["src"], ns["dst"]]).value_counts()
    is_hub = deg.index.isin(list(hubs))
    today = w[w["t"] >= k * graph.DAY_MINUTES]
    active = (set(today["src"]) | set(today["dst"])) - hubs
    near_hub = (set(ns.loc[ns["dst"].isin(hubs), "src"]) | set(ns.loc[ns["src"].isin(hubs), "dst"])) - hubs
    return {"transfers": len(w), "self_transfers": int(w["self_transfer"].sum()),
            "touching_hub": int((hub_src | hub_dst).sum()),
            "busiest_hub_degree": int(deg[is_hub].max()), "quietest_hub_degree": int(deg[is_hub].min()),
            "highest_non_hub_degree": int(deg[~is_hub].max()),
            "non_hub_p9999_degree": float(np.quantile(deg[~is_hub].to_numpy(), 0.9999)),
            "accounts_above_100": int((deg > 100).sum()), "hubs_above_100": int((deg[is_hub] > 100).sum()),
            "seeds": len(active), "seeds_next_to_hub": len(active & near_hub)}


def hub_partners_by_day(edges: pd.DataFrame, hubs: set) -> pd.DataFrame:
    """For each calendar day: the accounts trading with a hub (non-self), and hub transfers."""
    ns = edges[edges["self_transfer"] == 0]
    out = []
    for k, g in ns.groupby(ns["t"] // graph.DAY_MINUTES):
        partners = frozenset((set(g.loc[g["dst"].isin(hubs), "src"]) | set(g.loc[g["src"].isin(hubs), "dst"])) - hubs)
        out.append({"day": (graph.ORIGIN + pd.Timedelta(days=int(k))).strftime("%Y-%m-%d"),
                    "weekday": (graph.ORIGIN + pd.Timedelta(days=int(k))).strftime("%A"),
                    "partners": partners, "hub_transfers": int((g["src"].isin(hubs) | g["dst"].isin(hubs)).sum())})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- 2. coverage

def coverage_rows(edges: pd.DataFrame, day, hubs: set, n_nodes: int) -> list[dict]:
    """sampling.coverage on the day-D window, for non-hubs and for hubs."""
    w = graph.window_edges(edges, day)
    ei = np.stack([w["src"].to_numpy(), w["dst"].to_numpy()])
    non_hubs = [r | {"accounts_kind": "non_hub"} for r in sampling.coverage(ei, n_nodes, leave_out=sorted(hubs))]
    others = sorted(set(range(n_nodes)) - hubs)
    only_hubs = [r | {"accounts_kind": "hub"} for r in sampling.coverage(ei, n_nodes, leave_out=others)]
    return non_hubs + only_hubs


# ---------------------------------------------------------------- 3. S1/S2 on the real graphs

def seeds_of(rows: pd.DataFrame, hubs: set, day) -> pd.DataFrame:
    """Non-hub feature rows of day D: node_id and day only (no label column)."""
    r = rows[(pd.to_datetime(rows["day"]) == pd.Timestamp(day)) & ~rows["node_id"].isin(hubs)]
    return r[["node_id", "day"]].sort_values("node_id").reset_index(drop=True)


def real_checks(edges, rows, transforms, day, hubs, n_nodes, n_compare: int = 3) -> dict:
    seeds = seeds_of(rows, hubs, day)
    g = sampling.day_graph(edges, rows, transforms, day, seeds, n_nodes=n_nodes, hubs=hubs)
    end = sampling.window_bounds(day)[1]
    past = sampling.day_graph(edges[edges["t"] < end], rows[pd.to_datetime(rows["day"]) <= pd.Timestamp(day)],
                              transforms, day, seeds, n_nodes=n_nodes, hubs=hubs)
    full_same = sampling.batch_fingerprint(sampling.full_batch(g)) == sampling.batch_fingerprint(sampling.full_batch(past))
    # The sampler draws from torch's one global random state, so the two runs go one after the
    # other, never interleaved (interleaving changes the batches even on the same graph).
    past_prints = []
    for b in sampling.sampled_batches(past, CHECK_FANOUT, BATCH, seed=0, shuffle=False):
        past_prints.append(sampling.batch_fingerprint(b))
        if len(past_prints) == n_compare:
            break
    seen, n_batches, prints = [], 0, []
    for a in sampling.sampled_batches(g, CHECK_FANOUT, BATCH, seed=0, shuffle=False):  # guard on every batch
        seen.append(a.seed_nodes.numpy())
        n_batches += 1
        if len(prints) < n_compare:
            prints.append(sampling.batch_fingerprint(a))
    first_same = prints == past_prints and len(prints) == min(n_compare, n_batches)
    seen = np.concatenate(seen)
    return {"edges_per_type": int(g.data[sampling.SENDS].edge_index.shape[1]), "seeds": len(seeds),
            "full_guard_ok": True, "sampled_batches": n_batches, "sampled_guard_ok": True,
            "every_seed_once": bool(len(seen) == len(seeds) and np.array_equal(np.sort(seen), g.seed_index.numpy())),
            "full_identical_without_future": bool(full_same),
            f"first_{n_compare}_sampled_identical_without_future": bool(first_same)}, seeds


# ---------------------------------------------------------------- 4. GPU measurements

def measure(g, path: str, fanout=None, precision: str = "amp", repeats: int = 3) -> dict:
    import torch

    dev = torch.device("cuda")
    model = sampling.probe_model(seed=0).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "amp")

    def step(b):
        b = sampling.Batch(b.data.to(dev), b.seed_pos.to(dev), b.seed_nodes, None)
        with torch.autocast("cuda", dtype=torch.float16, enabled=precision == "amp"):
            logits = model(b)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), torch.zeros_like(logits.float()))
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    def one_pass():
        if path == "full":
            step(sampling.full_batch(g))
            return 1
        n = 0
        for b in sampling.sampled_batches(g, fanout, BATCH, seed=0):
            step(b)
            n += 1
        return n

    label = {"path": path, "fanout": "all" if fanout is None else "x".join(map(str, fanout)), "precision": precision}
    torch.cuda.reset_peak_memory_stats()
    try:
        one_pass()  # warm-up, not timed (its peak is kept: the first step allocates the most)
        torch.cuda.synchronize()
        times, steps = [], 0
        for _ in range(repeats):
            start = time.perf_counter()
            steps = one_pass()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
    except torch.OutOfMemoryError:
        peak = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        del model, opt
        torch.cuda.empty_cache()
        return label | {"status": "oom", "peak_mib": peak, "seconds_per_pass": None, "steps_per_pass": None,
                        "seeds_per_second": None, "repeats": repeats}
    seconds = statistics.median(times)
    peak = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    del model, opt
    torch.cuda.empty_cache()
    return label | {"status": "ok", "peak_mib": peak,
            "seconds_per_pass": round(seconds, 3), "steps_per_pass": steps,
            "seeds_per_second": round(len(g.seed_index) / seconds), "repeats": repeats}


# ---------------------------------------------------------------- main

def load_inputs():
    import build_graph as bg

    con = db.connect(ROOT / "data" / "mulewatch.duckdb", read_only=True)
    n_nodes = int(con.execute("SELECT count(*) FROM accounts").fetchone()[0])
    hubs = set(con.execute("SELECT node_id FROM accounts WHERE is_hub").df()["node_id"].astype(int))
    edges = bg.read_edges("train")
    rows = features.load_features("train", **SAVED, short_history=True)
    manifest = json.loads(GRAPH_MANIFEST.read_text(encoding="utf-8"))
    return n_nodes, hubs, edges, rows, manifest, bg.keys_checksum


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", action="store_true", help="also measure memory and time on the GPU")
    args = parser.parse_args()

    n_nodes, hubs, edges, rows, manifest, keys_checksum = load_inputs()
    out = []

    def put(section, day, name, value):
        out.append({"section": section, "day": day, "name": name, "value": value})

    put("inputs", "", "hubs", len(hubs))
    for day in TRAIN_DAYS:
        for name, value in hub_numbers(edges, hubs, day).items():
            put("hub_numbers", day, name, value)

    by_day = hub_partners_by_day(edges, hubs)
    for r in by_day.itertuples():
        put("hub_partners_by_day", r.day, f"partners ({r.weekday})", len(r.partners))
        put("hub_partners_by_day", r.day, "hub_transfers", r.hub_transfers)
    sets = dict(zip(by_day["day"], by_day["partners"]))
    for a, b in (("2022-09-03", "2022-09-04"), ("2022-09-05", "2022-09-06"), ("2022-09-03", "2022-09-05")):
        put("hub_partners_by_day", f"{a} vs {b}", "identical", sets[a] == sets[b])
        put("hub_partners_by_day", f"{a} vs {b}", "first_inside_second", sets[a] <= sets[b])

    for day in TRAIN_DAYS:
        for r in coverage_rows(edges, day, hubs, n_nodes):
            stem = f"{r['accounts_kind']}_{r['direction']}_k{r['budget']}"
            put("coverage", day, f"{stem}_accounts", r["accounts"])
            put("coverage", day, f"{stem}_accounts_complete", r["accounts_complete"])
            put("coverage", day, f"{stem}_transfers", r["transfers"])
            put("coverage", day, f"{stem}_transfers_kept", r["transfers_kept"])
            put("coverage", day, f"{stem}_max_degree", r["max_degree"])

    transforms = manifest["scaling"]
    graphs, all_seeds = {}, []
    for day in TRAIN_DAYS:
        result, seeds = real_checks(edges, rows, transforms, day, hubs, n_nodes)
        all_seeds.append(seeds)
        for name, value in result.items():
            put("real_checks", day, name, value)
        print(day, result, flush=True)
    seeds_ok = keys_checksum(pd.concat(all_seeds, ignore_index=True)) == manifest["seeds"]["checksum"]
    put("real_checks", "Sep 3-6", "seeds_equal_day12_checksum", seeds_ok)

    if args.gpu:
        from mulewatch import gpu_guard

        free = gpu_guard.check_now()
        put("gpu", "", "free_mib_before", free)
        for day in ("2022-09-03", "2022-09-06"):  # the largest window and the last learning day
            seeds = seeds_of(rows, hubs, day)
            g = sampling.day_graph(edges, rows, transforms, day, seeds, n_nodes=n_nodes, hubs=hubs)
            runs = [measure(g, "full", precision="amp"), measure(g, "full", precision="fp32")]
            runs += [measure(g, "sampled", fanout=f, precision="amp") for f in GPU_FANOUTS]
            for r in runs:
                stem = f"{r['path']}_{r['fanout']}_{r['precision']}"
                for name in ("status", "peak_mib", "seconds_per_pass", "steps_per_pass", "seeds_per_second"):
                    put("gpu", day, f"{stem}_{name}", r[name])
                print(day, r, flush=True)
            del g

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["section", "day", "name", "value"], lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    checks = [r["value"] for r in out if r["section"] == "real_checks" and isinstance(r["value"], bool)]
    ok = all(checks) and len(checks) > 0
    print("ALL REAL CHECKS PASS" if ok else "A REAL CHECK FAILED", f"({len(checks)} checks) ->", OUT_CSV)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
