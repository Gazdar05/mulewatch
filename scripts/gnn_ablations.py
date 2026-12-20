"""Day 16: GNN ablations on the TRAIN holdout only (fit Sep 3-5, check Sep 6). Rules: docs/gnn_ablations.md.

  .venv/Scripts/python scripts/gnn_ablations.py            every ablation that is not in the log yet
  .venv/Scripts/python scripts/gnn_ablations.py "no graph" one of them

The base is the setting picked on Day 15 (docs/gnn_manifest.json), trained like the Day 14 grid: early
stopping on Sep 6. Every ablation changes one thing. Reported only: the frozen GNN, its settings and the
budget never change because of a number here. Only TRAIN rows are loaded (train_gnn.load_graphs).
Log: docs/results/gnn_ablations.csv, one row per run, never replaced.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd  # noqa: E402

import train_gnn as tg  # noqa: E402
from mulewatch import ablations, gnn, graph, sampling  # noqa: E402

CSV = ROOT / "docs" / "results" / "gnn_ablations.csv"
MANIFEST = ROOT / "docs" / "gnn_manifest.json"
DAYS = tg.FIT_DAYS + (tg.CHECK_DAY,)
ALL = 1_000_000  # a budget above every account's transfers: the sampler takes them all


def window_of(kind: str, day: str) -> int:
    """'growing': every day since Sep 1 up to D; otherwise the 3-day window of Day 12."""
    return graph.day_index(day) + 1 if kind == "growing" else graph.WINDOW


def ablation_list(setting: dict) -> dict:
    """name -> what changes against the base: settings, graph, model or task."""
    out = {
        "base": {"note": "the Day 15 setting, nothing changed"},
        "base seed 1": {"cfg": {"seed": 1}, "note": "nothing changed but the seed: how much luck moves the score"},
        "base seed 2": {"cfg": {"seed": 2}, "note": "nothing changed but the seed: how much luck moves the score"},
        "no graph": {"graph": ablations.no_graph, "note": "the same 51 inputs, no transfer to hear from"},
        "budget 10": {"cfg": {"fanout_per_step": 10}, "note": "at most 10 transfers per direction per step (base 25)"},
        "no edge inputs": {"graph": ablations.no_edge_inputs, "note": "amount, format, self-transfer and age set to 0"},
        "no tree columns": {"graph": ablations.no_tree_columns, "note": "only 'active today' left of the 51 node inputs"},
        "hears from payers only": {"graph": lambda g: ablations.one_direction(g, sampling.SENDS),
                                   "note": "messages only from the accounts that paid it"},
        "hears from payees only": {"graph": lambda g: ablations.one_direction(g, sampling.REV),
                                   "note": "messages only from the accounts it paid"},
        "ego ids": {"train": {"make_model": ablations.ego_model}, "note": "one extra input: 1 for the accounts being scored"},
        "transfers rolled up": {"task": "transfers",
                                "note": "learns which transfers are laundering; account score = its highest transfer score"},
    }
    for layers in (1, 2, 3):
        if layers != setting["layers"]:
            out[f"{layers} layer{'s' if layers > 1 else ''}"] = {"cfg": {"layers": layers}, "note": f"base: {setting['layers']} layers"}
    for s in tg.SEEDS:  # D11 for the frozen setting: not an ablation, a leak check
        out[f"shuffled labels, seed {s}"] = {"cfg": {"seed": s}, "run": {"shuffle_seed": s, "epochs": setting["epochs"]},
                                             "note": f"scrambled answers, fixed {setting['epochs']} epochs, scored once: must stay below the stop line"}
    # the slow ones last: another set of graphs, then batches that hold nearly the whole graph
    out["growing graph"] = {"window": "growing", "note": "every transfer since Sep 1 up to the end of D (base: 3 days)"}
    out["budget all"] = {"cfg": {"fanout_per_step": ALL}, "note": "every transfer, in batches: hubs are not capped"}
    return out


def base_config() -> tuple[dict, dict]:
    setting = json.loads(MANIFEST.read_text(encoding="utf-8"))["setting"]
    cfg = gnn.with_settings(gnn.load_config(tg.CONFIG), **{k: setting[k] for k in ("hidden", "layers", "aggr", "lr", "seed")})
    if gnn.training_checksum(cfg) != setting["training_config_sha256"]:
        raise SystemExit("the settings file no longer gives the Day 15 setting")
    return cfg, setting


def done() -> set[str]:
    return set(pd.read_csv(CSV)["kind"]) if CSV.exists() else set()


def tasks(graphs: dict, extra: dict) -> dict:
    """The Sep 3-6 graphs with their target transfers (TRAIN labels)."""
    return {d: ablations.transfer_task(g, ablations.transfer_targets(extra["edges"], d, g.seed_index.numpy(), extra["labels"]))
            for d, g in graphs.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("only", nargs="?", help="the name of one ablation")
    only = parser.parse_args().only
    cfg, setting = base_config()
    every = ablation_list(setting)
    left = [n for n in ([only] if only else every) if n not in done()]
    print("to run:", left, flush=True)
    tg.setup_gpu()
    loaded, graphs = None, {}
    for name in left:
        spec = every[name]
        window = spec.get("window", "3 days")
        if loaded != window:
            graphs = {}
            graphs, checks = tg.load_graphs(window_of=lambda day, w=window: window_of(w, day),
                                            extra=lambda con, edges: {"edges": edges, "labels": ablations.transfer_labels(con, **tg.FILES)})
            extra, loaded = checks.pop("extra"), window
        use = {d: spec.get("graph", lambda g: g)(g) for d, g in graphs.items()}
        train = spec.get("train", {})
        if spec.get("task") == "transfers":
            use = tasks(use, extra)
            train = ablations.transfer_training([use[d] for d in tg.FIT_DAYS])
        tg.one_run(name, gnn.with_settings(cfg, **spec.get("cfg", {})), use, checks, note=spec["note"], csv=CSV,
                   **spec.get("run", {}), **train)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
