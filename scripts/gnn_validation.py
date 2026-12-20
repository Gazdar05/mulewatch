"""Day 15: the 8 validation tries of the GNN, then the final model. Rules: docs/gnn_definition.md, Day 15.

Run each step on its own, in this order (each refuses to run before the step it needs):
  .venv/Scripts/python scripts/gnn_validation.py freeze   D5: the 8 tries -> docs/model_plan_v2_gnn_tries.json (once)
      then commit that file: validation is refused while it is not committed
  .venv/Scripts/python scripts/gnn_validation.py tries    fit Sep 3-6, score Sep 7-8, one log row per try
  .venv/Scripts/python scripts/gnn_validation.py final    D7 rule P, two fits, D8 agree line, cut-off, frozen model
  .venv/Scripts/python scripts/gnn_validation.py report   breakdowns of the frozen model, reporting only
Every read of validation is written into docs/validation_use_log.md before it happens. There is
deliberately no way to score the two later parts of the data here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import train_gnn as tg  # noqa: E402  (also sets the deterministic CUDA flag before torch loads)
from mulewatch import features, gnn, graph, metrics, model, report, sampling, splits  # noqa: E402

TRIES_FILE = ROOT / "docs" / "model_plan_v2_gnn_tries.json"
LOG_CSV = ROOT / "docs" / "results" / "gnn_tuning_log.csv"
MANIFEST = ROOT / "docs" / "gnn_manifest.json"
MODEL_FILE = ROOT / "models" / "gnn_day15.pt"
USE_LOG = ROOT / "docs" / "validation_use_log.md"
RES = ROOT / "docs" / "results"
FIT_DAYS = tg.FIT_DAYS + (tg.CHECK_DAY,)
SCORE_DAYS = ("2022-09-07", "2022-09-08")
NOTE = ("F1 cut-off chosen on these same validation days, so F1 is slightly flattering; "
        "learned from TRAIN Sep 3-6 without hubs; known = positive on Sep 3-6; scores are raw (logits)")


# ---------------------------------------------------------------- the frozen tries (no validation read)

def make_plan(runs: pd.DataFrame) -> dict:
    """D5 applied to the Day 14 grid: which 8 settings, with their epochs frozen (never rescaled)."""
    seeds = runs[runs["kind"] == "seeds"]["pr_auc"]
    chosen, why = gnn.pick_tries(runs[runs["kind"] == "grid"], float(seeds.max() - seeds.min()))
    cfg = gnn.load_config(tg.CONFIG)
    tries = []
    for r in chosen.itertuples():
        c = gnn.with_settings(cfg, path=r.path, hidden=int(r.hidden), layers=int(r.layers), aggr=r.aggr, lr=float(r.lr))
        if gnn.training_checksum(c) != r.config_sha256:
            raise SystemExit(f"{r.run_id}: the settings file no longer gives the settings of that run")
        tries.append({"name": f"h{r.hidden}-l{r.layers}-{r.aggr}-lr{r.lr:g}", "hidden": int(r.hidden),
                      "layers": int(r.layers), "aggr": r.aggr, "lr": float(r.lr), "epochs": int(r.best_epoch),
                      "seed": c["train"]["seed"], "holdout_run": r.run_id, "training_config_sha256": r.config_sha256})
    return {"purpose": "The 8 GNN validation tries, fixed before any of them is run (docs/model_plan_v2.json, "
                       "docs/block_conditions.md D5). Nothing here may change after the first try.",
            "selection": why, "path": cfg["path"]["main"],
            "neighbour_budget_per_direction_per_step": cfg["path"]["fanout_per_step"],
            "fit_days": list(FIT_DAYS), "score_days": list(SCORE_DAYS),
            "epochs_rule": "the best epoch of the TRAIN-holdout run (3 fitting days), used as it is for 4 fitting days",
            "pick_rule": "D7, gnn.rule_p: fewer layers, smaller width, mean before sum, larger learning rate; the first "
                         "try at or above the lower 95% end of the best try (200 bootstrap draws)",
            "note": "TRAIN-holdout scores chose these settings. They are slightly optimistic and are not results.",
            "tries": tries}


def step_freeze(path: Path = TRIES_FILE) -> None:
    if path.exists():
        raise SystemExit(f"{path.name} already exists: the tries are frozen and are never re-made")
    if LOG_CSV.exists():
        raise SystemExit("validation tries are already logged: too late to freeze")
    plan = {"frozen_on": str(date.today()),
            "gnn_runs_csv_sha256": hashlib.sha256(tg.RUNS_CSV.read_bytes()).hexdigest()}
    plan |= make_plan(pd.read_csv(tg.RUNS_CSV))
    path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(plan, indent=2))
    print("\nsha256", hashlib.sha256(path.read_bytes()).hexdigest(), "\nNow commit this file.")


def frozen_plan(path: Path = TRIES_FILE, root: Path = ROOT) -> tuple[dict, str, str]:
    """(plan, sha256 of the file, commit that froze it). Refuses a file that is not committed as it is."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True).stdout.strip()

    if not path.exists():
        raise SystemExit("no frozen tries: run the freeze step and commit the file before touching validation")
    commit = git("log", "-1", "--format=%h", "--", str(path))
    if not commit or git("status", "--porcelain", "--", str(path)):
        raise SystemExit(f"{path.name} is not committed as it is now: commit it before touching validation")
    return json.loads(path.read_text(encoding="utf-8")), hashlib.sha256(path.read_bytes()).hexdigest(), commit


def todo(plan: dict, log: pd.DataFrame, sha: str) -> list[dict]:
    """The frozen tries that have not run yet. Each runs once, and there are never more than 8."""
    names = [t["name"] for t in plan["tries"]]
    if len(names) > gnn.TRIES:
        raise SystemExit(f"{len(names)} tries, the budget is {gnn.TRIES} (hard stop: ask Zayyan)")
    done = set(log["try"]) if len(log) else set()
    if done and set(log["tries_sha256"]) != {sha}:
        raise SystemExit("the log holds tries of another tries file (hard stop: ask Zayyan)")
    if done - set(names):
        raise SystemExit(f"logged tries {sorted(done - set(names))} are not in the frozen file (hard stop: ask Zayyan)")
    return [t for t in plan["tries"] if t["name"] not in done]


def read_log() -> pd.DataFrame:
    return pd.read_csv(LOG_CSV) if LOG_CSV.exists() else pd.DataFrame(columns=["try", "tries_sha256"])


def chosen_try(plan: dict, log: pd.DataFrame, sha: str) -> dict:
    left = todo(plan, log, sha)
    if left:
        raise SystemExit(f"{len(plan['tries']) - len(left)} of {len(plan['tries'])} tries are logged: finish them first")
    name = gnn.rule_p(log)
    return next(t for t in plan["tries"] if t["name"] == name)


def log_read(stage: str, what: str, why: str, changed: str, path: Path = USE_LOG) -> int:
    """Write one numbered row into the validation use log, before the read happens."""
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = [(i, int(m.group(1))) for i, line in enumerate(lines) if (m := re.match(r"\| (\d+) \|", line))]
    at, number = rows[-1][0] + 1, rows[-1][1] + 1
    lines.insert(at, f"| {number} | {date.today()} | {stage} | {what} | {why} | {changed} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return number


# ---------------------------------------------------------------- graphs and scores

def validation_graph(edges: pd.DataFrame, rows: pd.DataFrame, scaling: dict, day: str, n_nodes: int):
    """The day-D graph for scoring: every active account of D is scored, hubs too (Day 12, 5a: scored
    and reported like the tree's hubs, never learned from). No label goes in."""
    on_day = rows[pd.to_datetime(rows["day"]) == pd.Timestamp(day)]
    return sampling.day_graph(edges, rows, scaling, day, on_day[["node_id", "day"]], n_nodes=n_nodes)


def load_validation_graphs() -> list:
    import build_graph as bg

    manifest = json.loads(tg.GRAPH_MANIFEST.read_text(encoding="utf-8"))
    parts = []
    for part in ("train", "validation"):
        parts.append(bg.read_edges(part))
        if bg.edges_checksum(parts[-1]) != manifest["parts"][part]["checksum"]:
            raise SystemExit(f"{part} edges differ from docs/graph_manifest.json")
    edges = pd.concat(parts, ignore_index=True)
    rows = features.load_features("validation", **tg.SAVED)
    graphs = [validation_graph(edges, rows, manifest["scaling"], d, manifest["node_count"]) for d in SCORE_DAYS]
    for g, d in zip(graphs, SCORE_DAYS):
        if g.data[sampling.SENDS].edge_index.shape[1] != manifest["real_checks"][d]["edges"]:
            raise SystemExit(f"the {d} graph differs from docs/graph_manifest.json")
    return graphs


def score_frame(graphs, scores) -> pd.DataFrame:
    parts = [pd.DataFrame({"node_id": np.asarray(g.seed_index).astype(np.int64), "day": g.day, "score": s})
             for g, s in zip(graphs, scores)]
    return pd.concat(parts, ignore_index=True)


def score_validation(net, cfg: dict, graphs) -> pd.DataFrame:
    return score_frame(graphs, [gnn.score(net, g, cfg, device="cuda") for g in graphs])


def settings(t: dict) -> dict:
    cfg = gnn.with_settings(gnn.load_config(tg.CONFIG), hidden=t["hidden"], layers=t["layers"], aggr=t["aggr"],
                            lr=t["lr"], seed=t["seed"])
    if gnn.training_checksum(cfg) != t["training_config_sha256"]:
        raise SystemExit(f"{t['name']}: the settings file no longer gives the frozen settings (hard stop)")
    return cfg


def fit(t: dict, cfg: dict, fit_graphs):
    import torch

    torch.cuda.empty_cache()

    def log(r):
        print(f"  epoch {r['epoch']:3d} of {t['epochs']} loss {r['loss']:.4f}", flush=True)

    try:
        result = gnn.train(fit_graphs, cfg, epochs=t["epochs"], device="cuda", log=log)
    except torch.OutOfMemoryError:
        raise SystemExit(f"STOP: {t['name']} needs more than {tg.FIT_LINE_MIB} MiB (hard stop: ask Zayyan)")
    if result.peak_mib > tg.FIT_LINE_MIB:
        raise SystemExit(f"STOP: {t['name']} peaked at {result.peak_mib:.0f} MiB (hard stop: ask Zayyan)")
    return result


def truth_and_known():
    """Validation labels and reporting tags, and the accounts positive on Sep 3-6 (from TRAIN)."""
    from mulewatch import baselines, db

    con = db.connect(ROOT / "data" / "mulewatch.duckdb", read_only=True)
    truth = baselines.truth(con, "validation", **tg.FILES)
    learned = baselines.truth(con, "train", **tg.FILES)
    return con, truth, model.known_accounts(learned[learned["day"] >= model.LEARN_START])


def headline(table: pd.DataFrame) -> dict:
    v = table.set_index("view")
    return {"pr_auc": v.loc["all", "pr_auc"], "pr_auc_low": v.loc["all", "pr_auc_low"],
            "pr_auc_high": v.loc["all", "pr_auc_high"], "pr_auc_no_hubs": v.loc["no hubs", "pr_auc"],
            "pr_auc_no_hubs_low": v.loc["no hubs", "pr_auc_low"], "pr_auc_no_hubs_high": v.loc["no hubs", "pr_auc_high"],
            "pr_auc_new": v.loc["new accounts", "pr_auc"],
            "pr_auc_new_no_hubs": v.loc["new accounts, no hubs", "pr_auc"],
            "precision_100": v.loc["all", "precision_100"], "recall_100": v.loc["all", "recall_100"]}


def check_stops(row: dict, base_rate: float) -> None:
    """D11, kept in every run: no score above 0.70, and new accounts never above all accounts."""
    stops = tg.stop_reasons({"pr_auc": row["pr_auc"], "pr_auc_new": row["pr_auc_new"], "base_rate": base_rate}, "try")
    if stops:
        raise SystemExit("STOP (hard stop, ask Zayyan): " + "; ".join(stops))


# ---------------------------------------------------------------- the steps that read validation

def step_tries() -> None:
    import train_tree as tt

    plan, sha, commit = frozen_plan()
    left = todo(plan, read_log(), sha)
    print(f"frozen tries: commit {commit}, sha256 {sha}; {len(left)} to run", flush=True)
    if left:
        graphs, _ = tg.load_graphs()
        tg.setup_gpu()
        score_graphs = load_validation_graphs()
        truth, known = truth_and_known()[1:]
    for t in left:
        k = plan["tries"].index(t) + 1
        print(f"\n== try {k} of {len(plan['tries'])}: {t['name']}", flush=True)
        cfg = settings(t)
        result = fit(t, cfg, [graphs[d] for d in FIT_DAYS])
        log_read(f"Day 15, GNN try {k} of 8",
                 f"Validation graph inputs and truth, with the try {t['name']} ({t['epochs']} epochs) fitted on Sep 3-6",
                 f"One of the 8 frozen tries (tries file commit {commit}, `gnn_tuning_log.csv`)",
                 "Only through rule P, written before")
        scores = score_validation(result.model, cfg, score_graphs)
        row = {"try": t["name"], **{c: t[c] for c in ("hidden", "layers", "aggr", "lr", "epochs", "seed")},
               "fanout": "x".join(map(str, gnn.fanout(cfg))), "pos_weight": result.pos_weight,
               **headline(metrics.evaluate(truth, scores, known=known)),
               "max_abs_score": float(scores["score"].abs().max()), "final_loss": result.history[-1]["loss"],
               "seconds": round(result.seconds, 1), "peak_mib": round(result.peak_mib, 1),
               "score_checksum": model.score_checksum(scores)[:16], "tries_sha256": sha, "tries_commit": commit} | tt.stamp()
        pd.DataFrame([row]).to_csv(LOG_CSV, mode="a", header=not LOG_CSV.exists(), index=False, float_format="%.6g",
                                   lineterminator="\n")
        tg.RUNS_DIR.mkdir(exist_ok=True)
        np.savez_compressed(tg.RUNS_DIR / f"try-{t['name']}-scores.npz", node_id=scores["node_id"].to_numpy(),
                            day=scores["day"].dt.day.to_numpy(), score=scores["score"].to_numpy())
        print(f"  -> validation PR-AUC {row['pr_auc']:.4f} ({row['pr_auc_low']:.4f}-{row['pr_auc_high']:.4f}), no hubs "
              f"{row['pr_auc_no_hubs']:.4f}, new accounts {row['pr_auc_new']:.4f}, largest score "
              f"{row['max_abs_score']:.1f}, {row['seconds']:.0f} s, peak {row['peak_mib']:.0f} MiB", flush=True)
        check_stops(row, float(truth["label"].mean()))
    print("\nrule P picks:", chosen_try(plan, read_log(), sha)["name"])


def step_final() -> None:
    import train_tree as tt

    if MANIFEST.exists():
        raise SystemExit(f"{MANIFEST.name} already exists: the final GNN is frozen")
    plan, sha, commit = frozen_plan()
    t = chosen_try(plan, read_log(), sha)
    cfg = settings(t)
    if tg.git("status", "--porcelain", "--", "configs/gnn.toml"):
        raise SystemExit("configs/gnn.toml is not committed: the agree line (D8) must be committed before the final fit")
    agree_commit = tg.git("log", "-1", "--format=%h", "--", "configs/gnn.toml")
    print(f"final GNN: {t['name']}, {t['epochs']} epochs; agree line {cfg['agree']} from commit {agree_commit}", flush=True)
    graphs, checks = tg.load_graphs()
    free = tg.setup_gpu()
    results = [fit(t, cfg, [graphs[d] for d in FIT_DAYS]) for _ in range(2)]
    score_graphs = load_validation_graphs()
    truth, known = truth_and_known()[1:]
    log_read("Day 15, final GNN",
             f"Validation graph inputs and truth, with the picked setting {t['name']} fitted twice on Sep 3-6",
             "Do the two fits agree (D8), the F1 cut-off, and the full report (`results.csv`)", "The F1 cut-off only")
    scores = [score_validation(r.model, cfg, score_graphs) for r in results]
    tables = [metrics.evaluate(truth, s, known=known) for s in scores]
    pr = [headline(x)["pr_auc"] for x in tables]
    verdict = gnn.fits_agree(scores[0], scores[1], pr[0], pr[1], cfg["agree"])
    print("two fits:", pr, verdict, flush=True)
    if not verdict["agree"]:
        raise SystemExit("STOP (hard stop, ask Zayyan): the two final fits do not agree (D8)")
    check_stops(headline(tables[0]), float(truth["label"].mean()))
    model_sha = gnn.save_model(results[0].model, cfg, MODEL_FILE)
    again = score_validation(gnn.load_model(MODEL_FILE, cfg, model_sha).to("cuda"), cfg, score_graphs)
    if model.score_checksum(again) != model.score_checksum(scores[0]):
        raise SystemExit("the saved model does not give the same scores as the fit: stop")
    split_checksum = splits.verify(**tg.FILES)["account_days"][:16]
    run = f"gnn {t['name']} (sampled, budget {cfg['path']['fanout_per_step']})"
    tt.write_csv(tt.result_rows(run, "model", tables[0], split_checksum).assign(notes=NOTE), tt.RESULTS_CSV,
                 ["run", "part", "view"])
    manifest = {
        "model_file": MODEL_FILE.relative_to(ROOT).as_posix() + " (gitignored)", "model_sha256": model_sha,
        "run_name": run, "picked_by": "gnn.rule_p on the 8 tries", "tries_file_commit": commit, "tries_file_sha256": sha,
        "setting": t, "config": cfg, "training_config_sha256": gnn.training_checksum(cfg), "fitted_on": list(FIT_DAYS),
        "class_weight": results[0].pos_weight, "learning_rows": sum(len(graphs[d].seed_index) for d in FIT_DAYS), **checks,
        "node_inputs": list(graph.NODE_INPUTS), "edge_inputs": list(graph.EDGE_FEATURES), "window_days": graph.WINDOW,
        "validation_score_checksum": model.score_checksum(scores[0]), "scoring_seed": 0,
        "f1_cutoff": float(tables[0].set_index("view").loc["all", "f1_cutoff"]),
        "f1_cutoff_note": "on the raw score (logit); chosen on validation (pooled Sep 7-8), frozen for the test",
        "two_fits": {"agree_line": cfg["agree"], "agree_line_commit": agree_commit, "pr_auc": [float(p) for p in pr],
                     "seconds": [round(r.seconds, 1) for r in results],
                     "peak_mib": [round(r.peak_mib, 1) for r in results]} | verdict,
        "split_checksum": split_checksum, "gpu_free_mib_at_start": free, "written_on": str(date.today())} | tt.stamp()
    MANIFEST.write_text(json.dumps(manifest, indent=2, default=float) + "\n", encoding="utf-8", newline="\n")
    print(tables[0].set_index("view")[["rows", "positives", "pr_auc", "pr_auc_low", "pr_auc_high", "f1", "recall_50",
                                       "ceiling_50", "recall_100", "ceiling_100", "recall_200", "ceiling_200"]]
          .to_string(float_format=lambda x: f"{x:.4f}"))


def frozen_gnn():
    """(network on the GPU, settings, manifest) of the frozen final model, its file checked."""
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return gnn.load_model(MODEL_FILE, manifest["config"], manifest["model_sha256"]).to("cuda"), manifest["config"], manifest


def step_report() -> None:
    tg.setup_gpu()
    net, cfg, manifest = frozen_gnn()
    score_graphs = load_validation_graphs()
    con, truth, known = truth_and_known()
    log_read("Day 15, report", "Validation graph inputs, truth, pattern types and payment formats, with the frozen GNN",
             "Breakdowns and the budget curve (`gnn_pattern_breakdown.csv`, `gnn_format_breakdown.csv`, "
             "`gnn_budget_curve.csv`)", "No")
    scores = score_validation(net, cfg, score_graphs)
    if model.score_checksum(scores) != manifest["validation_score_checksum"]:
        raise SystemExit("the frozen GNN does not give its recorded scores: stop")
    out = report.breakdowns(metrics.join_scores(truth, scores), report.positive_tags(con, "validation", **tg.FILES), known)
    for name, table in out.items():
        table.to_csv(RES / f"gnn_{name}.csv", index=False, float_format="%.6g", lineterminator="\n")
    for name, by in (("pattern_breakdown", "typology"), ("format_breakdown", "payment_format")):
        t = out[name]
        print(t[t["view"] == "all"][[by, "positives", "share_100", "share_1000"]]
              .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    c = out["budget_curve"]
    print(c[c["view"] == "all"][["k", "hits", "precision", "recall", "ceiling", "recall_listed", "recall_unlisted"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["freeze", "tries", "final", "report"])
    step = parser.parse_args().step
    {"freeze": step_freeze, "tries": step_tries, "final": step_final, "report": step_report}[step]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
