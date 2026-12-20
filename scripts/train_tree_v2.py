"""Day 17b: tree v2, tree v1 with regularisation, same 8-try budget as the GNN. Rules: docs/tree_v2_definition.md.

Run each step on its own, in this order (each refuses to run before the step it needs):
  .venv/Scripts/python scripts/train_tree_v2.py holdout   TRAIN only: 36 settings, fit Sep 3-5, check Sep 6
  .venv/Scripts/python scripts/train_tree_v2.py freeze    the 8 best stable ones -> docs/model_plan_v2_tries.json (once)
      then commit that file: validation is refused while it is not committed
  .venv/Scripts/python scripts/train_tree_v2.py tries     fit Sep 3-6, score Sep 7-8, one log row per try
  .venv/Scripts/python scripts/train_tree_v2.py final     rule P, two fits with equal checksums, cut-off, headline rule
  .venv/Scripts/python scripts/train_tree_v2.py shuffle   TRAIN only: labels in random order (must score like guessing)
Every read of validation is written into docs/validation_use_log.md before it happens. Tree v1 is never
opened for writing, and there is deliberately no way to score the two later parts of the data here.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
import time
import tomllib
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import lightgbm as lgb  # noqa: E402
import pandas as pd  # noqa: E402

import gnn_validation as gv  # noqa: E402  (the frozen-tries, 8-try and logging guards of Day 15)
import train_tree as tt  # noqa: E402
from mulewatch import db, metrics, model, report, splits  # noqa: E402

CONFIG = ROOT / "configs" / "tree_v2.toml"
RES = ROOT / "docs" / "results"
HOLDOUT_CSV, TUNING_CSV = RES / "tree_v2_holdout.csv", RES / "tree_v2_tuning_log.csv"
SHUFFLE_CSV = RES / "tree_v2_shuffled.csv"
TRIES_FILE = ROOT / "docs" / "model_plan_v2_tries.json"
MANIFEST = ROOT / "docs" / "tree_v2_manifest.json"
MODEL_FILE = ROOT / "models" / "tree_v2.txt"
SETTINGS = model.EXTRA_SETTINGS
TRIES, SHUFFLE_SEEDS = 8, (1, 2, 3)


# ---------------------------------------------------------------- rules (no data)

def load_config(path: Path = CONFIG) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def grid(cfg: dict) -> list[dict]:
    return [dict(zip(SETTINGS, values)) for values in itertools.product(*(cfg["grid"][s] for s in SETTINGS))]


def name_of(s: dict) -> str:
    return "l2={lambda_l2:g} hess={min_sum_hessian_in_leaf:g} step={max_delta_step:g} lr={learning_rate:g}".format(**s)


def pick_tries(holdout: pd.DataFrame, max_raw: float, n: int = TRIES) -> pd.DataFrame:
    """The n stable settings with the highest Sep 6 PR-AUC."""
    ok = holdout[holdout["max_raw_check"] <= max_raw].sort_values("pr_auc_all", ascending=False, kind="stable")
    if len(ok) < n:
        raise SystemExit(f"only {len(ok)} stable settings, need {n} (hard stop: ask Zayyan)")
    return ok.head(n)


def rule_p(tries: pd.DataFrame, v1: dict) -> str:
    """The first try at or above the lower 95% end of the best one, going from the fewest settings
    changed against tree v1 to the most, then from smaller to larger values."""
    low = tries.loc[tries["pr_auc"].idxmax(), "pr_auc_low"]
    changed = sum((tries[s] != v1[s]).astype(int) for s in SETTINGS)
    t = tries.assign(_changed=changed).sort_values(["_changed", *SETTINGS], kind="stable")
    return str(t.loc[t["pr_auc"] >= low, "try"].iloc[0])


def make_plan(holdout: pd.DataFrame) -> dict:
    cfg = load_config()
    tries = [{"name": name_of(r), **{s: float(r[s]) for s in SETTINGS}, "rounds": int(r["best_round"])}
             for r in pick_tries(holdout, cfg["stability"]["max_raw_score"]).to_dict("records")]
    return {"purpose": "The 8 tree v2 validation tries, fixed before any of them is run (docs/model_plan_v2.json).",
            "selection": f"the 8 highest Sep 6 PR-AUCs among the settings with no raw score above "
                         f"{cfg['stability']['max_raw_score']:g} on Sep 6 ({int((holdout['max_raw_check'] <= cfg['stability']['max_raw_score']).sum())} "
                         f"of {len(holdout)} settings are stable)",
            "fixed": cfg["fixed"], "v1": cfg["v1"],
            "rounds_rule": "the best round of the TRAIN holdout (3 fitting days), used as it is for 4 fitting days",
            "pick_rule": "rule P: fewest settings changed from tree v1, then smaller values; the first try at or above the "
                         "lower 95% end of the best try (200 bootstrap draws)",
            "headline_rule": "D17, committed on 2026-12-20 (docs/block_conditions.md): tree v2 is the headline tree only if "
                             f"its lower 95% end is above {model.TREE_V1_PR_AUC}",
            "tries": tries}


# ---------------------------------------------------------------- steps

def fit(rows: pd.DataFrame, s: dict, rounds: int, stop_rows=None) -> lgb.Booster:
    fixed = load_config()["fixed"]
    return model.fit(rows, tt.F, num_leaves=fixed["num_leaves"], min_leaf=fixed["min_leaf"], rounds=rounds,
                     stop_rows=stop_rows, stop_after=fixed["stop_after"], extra={k: s[k] for k in SETTINGS})


def largest_raw(booster, rows: pd.DataFrame) -> float:
    return float(model.score(booster, rows, tt.F, raw=True)["score"].abs().max())


def step_holdout(con) -> None:
    cfg = load_config()
    fit_rows, check_rows = model.holdout_parts(tt.train_rows(con))
    done = set(pd.read_csv(HOLDOUT_CSV)["setting"]) if HOLDOUT_CSV.exists() else set()
    for i, s in enumerate(grid(cfg), start=1):
        if name_of(s) in done:
            continue
        start = time.perf_counter()
        b = fit(fit_rows, s, cfg["fixed"]["max_rounds"], stop_rows=check_rows)
        h = tt.holdout_check(b, tt.F, fit_rows, check_rows)
        row = {"setting": name_of(s), **s, "best_round": b.best_iteration, "pr_auc_all": h["pr_auc_all"],
               "pr_auc_new": h["pr_auc_new"], "max_raw_check": largest_raw(b, check_rows),
               "max_raw_fit": largest_raw(b, fit_rows), "fit_rows": len(fit_rows), "check_rows": len(check_rows),
               "seconds": round(time.perf_counter() - start, 1)} | tt.stamp()
        tt.write_csv(pd.DataFrame([row]), HOLDOUT_CSV, ["setting"])
        print(f"{i:2d}/36 {row['setting']:38s} round {row['best_round']:4d}  Sep 6 PR-AUC {row['pr_auc_all']:.4f}  new "
              f"{row['pr_auc_new']:.4f}  largest raw score {row['max_raw_check']:.1f}  {row['seconds']:.0f} s", flush=True)
        gv.check_stops({"pr_auc": h["pr_auc_all"], "pr_auc_new": h["pr_auc_new"]}, h["positives"] / h["rows"])


def step_freeze() -> None:
    if TRIES_FILE.exists():
        raise SystemExit(f"{TRIES_FILE.name} already exists: the tries are frozen and are never re-made")
    if TUNING_CSV.exists():
        raise SystemExit("validation tries are already logged: too late to freeze")
    holdout = pd.read_csv(HOLDOUT_CSV)
    if set(holdout["setting"]) != {name_of(s) for s in grid(load_config())}:
        raise SystemExit("the holdout step is not finished")
    plan = {"frozen_on": str(date.today()), "holdout_csv_sha256": hashlib.sha256(HOLDOUT_CSV.read_bytes()).hexdigest()} | make_plan(holdout)
    TRIES_FILE.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(plan, indent=2), "\nsha256", hashlib.sha256(TRIES_FILE.read_bytes()).hexdigest(), "\nNow commit this file.")


def read_log() -> pd.DataFrame:
    return pd.read_csv(TUNING_CSV) if TUNING_CSV.exists() else pd.DataFrame(columns=["try", "tries_sha256"])


def step_tries(con) -> None:
    plan, sha, commit = gv.frozen_plan(TRIES_FILE)
    left = gv.todo(plan, read_log(), sha)
    rows = tt.train_rows(con)
    truth, val, known = tt.validation_parts(con)
    for t in left:
        k = plan["tries"].index(t) + 1
        start = time.perf_counter()
        b = fit(rows, t, t["rounds"])
        gv.log_read(f"Day 17b, tree v2 try {k} of {TRIES}",
                    f"Validation features and truth, with the try {t['name']} ({t['rounds']} rounds) fitted on Sep 3-6",
                    f"One of the 8 frozen tries (tries file commit {commit}, `tree_v2_tuning_log.csv`)",
                    "Only through rule P, written before")
        scores = model.score(b, val, tt.F, raw=True)
        row = {"try": t["name"], **{s: t[s] for s in SETTINGS}, "rounds": t["rounds"], "weight": model.class_weight(rows),
               **gv.headline(metrics.evaluate(truth, scores, known=known)), "max_raw_score": float(scores["score"].abs().max()),
               "seconds": round(time.perf_counter() - start, 1), "score_checksum": model.score_checksum(scores)[:16],
               "tries_sha256": sha, "tries_commit": commit} | tt.stamp()
        tt.write_csv(pd.DataFrame([row]), TUNING_CSV, ["try"])
        print(f"try {k}: {t['name']:38s} PR-AUC {row['pr_auc']:.4f} ({row['pr_auc_low']:.4f}-{row['pr_auc_high']:.4f})  no hubs "
              f"{row['pr_auc_no_hubs']:.4f}  new {row['pr_auc_new']:.4f}  largest raw {row['max_raw_score']:.1f}", flush=True)
        gv.check_stops(row, float(truth["label"].mean()))
    print("rule P picks:", picked(plan, sha)["name"])


def picked(plan: dict, sha: str) -> dict:
    log = read_log()
    left = gv.todo(plan, log, sha)
    if left:
        raise SystemExit(f"{len(plan['tries']) - len(left)} of {len(plan['tries'])} tries are logged: finish them first")
    name = rule_p(log, plan["v1"])
    return next(t for t in plan["tries"] if t["name"] == name)


def step_final(con) -> None:
    if MANIFEST.exists():
        raise SystemExit(f"{MANIFEST.name} already exists: tree v2 is frozen")
    plan, sha, commit = gv.frozen_plan(TRIES_FILE)
    t = picked(plan, sha)
    rows = tt.train_rows(con)
    truth, val, known = tt.validation_parts(con)
    boosters = [fit(rows, t, t["rounds"]) for _ in range(2)]
    gv.log_read("Day 17b, final tree v2", f"Validation features, truth, pattern types and payment formats, with {t['name']} "
                "fitted twice on Sep 3-6", "The F1 cut-off, the headline rule (D17) and the full report (`results.csv`, "
                "`tree_v2_*_breakdown.csv`, `tree_v2_budget_curve.csv`)", "The F1 cut-off and the headline tree, by rules written before")
    scores = [model.score(b, val, tt.F, raw=True) for b in boosters]
    sums = [model.score_checksum(s) for s in scores]
    print(f"tree v2: {t['name']}, {t['rounds']} rounds. Two fits, score checksums:\n  {sums[0]}\n  {sums[1]}")
    if sums[0] != sums[1]:
        raise SystemExit("the two fits differ: not reproducible, stop")
    table = metrics.evaluate(truth, scores[0], known=known)
    head = gv.headline(table)
    gv.check_stops(head, float(truth["label"].mean()))
    MODEL_FILE.parent.mkdir(exist_ok=True)
    boosters[0].save_model(str(MODEL_FILE))
    split_checksum = splits.verify(**tt.FILES)["account_days"][:16]
    run = f"tree v2 {t['name']}"
    tt.write_csv(tt.result_rows(run, "model", table, split_checksum).assign(
        notes=tt.NOTE + "; scores are raw (log-odds)"), tt.RESULTS_CSV, ["run", "part", "view"])
    out = report.breakdowns(metrics.join_scores(truth, scores[0]), report.positive_tags(con, "validation", **tt.FILES), known)
    for name, frame in out.items():
        frame.to_csv(RES / f"tree_v2_{name}.csv", index=False, float_format="%.6g", lineterminator="\n")
    manifest = {"model_file": MODEL_FILE.relative_to(ROOT).as_posix() + " (gitignored)",
                "model_sha256": hashlib.sha256(MODEL_FILE.read_bytes()).hexdigest(), "run_name": run,
                "validation_score_checksum": sums[0], "setting": t, "fixed": plan["fixed"], "tries_file_commit": commit,
                "tries_file_sha256": sha, "class_weight": model.class_weight(rows), "learning_rows": len(rows),
                "learning_positives": int(rows["label"].sum()), "columns": tt.F,
                "f1_cutoff": float(table.loc[table["view"] == "all", "f1_cutoff"].iloc[0]),
                "f1_cutoff_note": "on the raw score (log-odds); chosen on validation (pooled Sep 7-8), frozen for the test",
                "headline_rule": {"v1_pr_auc": model.TREE_V1_PR_AUC, "v2_pr_auc": head["pr_auc"], "v2_lower_end": head["pr_auc_low"],
                                  "headline_tree": model.headline_tree(head["pr_auc_low"])},
                "split_checksum": split_checksum, "lightgbm": lgb.__version__, "params": model.BASE_PARAMS,
                "written_on": str(date.today())} | tt.stamp()
    MANIFEST.write_text(json.dumps(manifest, indent=2, default=float) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(manifest["headline_rule"], indent=1))
    print(table.set_index("view")[["rows", "positives", "pr_auc", "pr_auc_low", "pr_auc_high", "f1", "recall_100", "ceiling_100"]]
          .to_string(float_format=lambda x: f"{x:.4f}"))


def step_shuffle(con) -> None:
    """TRAIN only: the frozen setting on shuffled labels, fixed rounds, scored once on Sep 6 (the Day 10 check)."""
    t = json.loads(MANIFEST.read_text(encoding="utf-8"))["setting"]
    fit_rows, check_rows = model.holdout_parts(tt.train_rows(con))
    base = float(check_rows["label"].mean())
    for seed in SHUFFLE_SEEDS:
        h = tt.holdout_check(fit(model.shuffled_labels(fit_rows, seed), t, t["rounds"]), tt.F, fit_rows, check_rows)
        tt.write_csv(pd.DataFrame([{"seed": seed, "pr_auc": h["pr_auc_all"], "base_rate": base, "stop_line": 2 * base} | tt.stamp()]),
                     SHUFFLE_CSV, ["seed"])
        print(f"shuffled labels, seed {seed}: Sep 6 PR-AUC {h['pr_auc_all']:.5f} (stop line {2 * base:.5f})")
        if h["pr_auc_all"] >= 2 * base:
            raise SystemExit("STOP (hard stop, ask Zayyan): shuffled labels score above the line")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["holdout", "freeze", "tries", "final", "shuffle"])
    step = p.parse_args().step
    if step == "freeze":
        step_freeze()
        return 0
    con = db.connect(ROOT / "data" / "mulewatch.duckdb", read_only=True)
    {"holdout": step_holdout, "tries": step_tries, "final": step_final, "shuffle": step_shuffle}[step](con)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
