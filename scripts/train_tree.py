"""Day 9: train the tree model in a fixed order. Rules: docs/model_definition.md.

Run each step on its own, in this order (each refuses to run before the step it needs):
  .venv/Scripts/python scripts/train_tree.py holdout     TRAIN only: fit Sep 3-5, check Sep 6
  .venv/Scripts/python scripts/train_tree.py freeze      rule H -> docs/model_plan.json (once)
  .venv/Scripts/python scripts/train_tree.py tries       the 4 validation tries -> tuning_log.csv
  .venv/Scripts/python scripts/train_tree.py final       rule P, the final model (fitted twice), cut-off
  .venv/Scripts/python scripts/train_tree.py ablations   A-F on the TRAIN holdout and on validation
There is deliberately no way to score the test or stress parts here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import lightgbm as lgb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mulewatch import baselines, db, features, metrics, model, splits  # noqa: E402

RESULTS_DIR = ROOT / "docs" / "results"
HOLDOUT_CSV, TUNING_CSV = RESULTS_DIR / "holdout.csv", RESULTS_DIR / "tuning_log.csv"
ABLATION_CSV, RESULTS_CSV = RESULTS_DIR / "ablations.csv", RESULTS_DIR / "results.csv"
PLAN, MANIFEST = ROOT / "docs" / "model_plan.json", ROOT / "docs" / "model_manifest.json"
MODEL_FILE = ROOT / "models" / "tree_day9.txt"
FILES = dict(out_dir=ROOT / "data" / "splits", manifest_path=ROOT / "docs" / "split_manifest.json")
SAVED = dict(features_dir=ROOT / "data" / "features", manifest_path=ROOT / "docs" / "feature_manifest.json")

LEAVES, HOLDOUT_MIN_LEAF = (15, 63), (50, 200, 1000)
MAX_ROUNDS, STOP_AFTER = 3000, 100
F = list(features.FEATURES)
MONEY = ["usd_out", "usd_in", "max_usd_out", "max_usd_in", "max_usd_ach", "max_match", "total_match",
         "prev_usd_out", "prev_usd_in", "best_match_today", "best_match_3d"]
DAY7 = list(features.FEATURES[30:36])
ABLATIONS = {
    "A all 40": F,
    "B without Day 8": list(features.DAY7_FEATURES),
    "C without in_partners_3d": [c for c in F if c != "in_partners_3d"],
    "D Day 6 only": list(features.DAY6_FEATURES),
    "E without Day 7": [c for c in F if c not in DAY7],
    "F without money columns": [c for c in F if c not in MONEY],
}
NOTE = ("F1 cut-off chosen on these same validation days, so F1 is slightly flattering; "
        "learned from TRAIN Sep 3-6 without hubs; known = positive on Sep 3-6")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def stamp() -> dict:
    return {"git_commit": git("rev-parse", "--short", "HEAD"),
            "uncommitted_code": bool(git("status", "--porcelain", "--", "src", "scripts"))}


def write_csv(frame: pd.DataFrame, path: Path, key: list[str]) -> None:
    """Add rows to a CSV; rows with the same key are replaced, the rest are kept."""
    if path.exists():
        old = pd.read_csv(path)
        again = pd.MultiIndex.from_frame(old[key].astype(str)).isin(pd.MultiIndex.from_frame(frame[key].astype(str)))
        frame = pd.concat([old[~again], frame], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format="%.6g", lineterminator="\n")


def train_rows(con) -> pd.DataFrame:
    return model.learning_rows(features.load_features("train", **SAVED), baselines.truth(con, "train", **FILES))


def holdout_check(booster, columns, fit_rows: pd.DataFrame, check_rows: pd.DataFrame) -> dict:
    """Sep 6 (TRAIN, no hubs): PR-AUC on all rows, on new accounts only, inside known accounts."""
    s = model.score(booster, check_rows, columns)["score"].to_numpy()
    y = check_rows["label"].to_numpy()
    known = check_rows["node_id"].isin(model.known_accounts(fit_rows)).to_numpy()
    out = {"rows": len(y), "positives": int(y.sum()), "known_rows": int(known.sum()),
           "known_positives": int(y[known].sum()), "new_positives": int(y[~known].sum()),
           "pr_auc_all": metrics.pr_auc(y, s), "pr_auc_new": metrics.pr_auc(y[~known], s[~known]),
           "pr_auc_inside_known": metrics.pr_auc(y[known], s[known])}
    on_list = metrics._chance_on_list(s, metrics.MAIN_K)
    out["found_100_known"] = float((on_list * y)[known].sum())
    out["found_100_new"] = float((on_list * y)[~known].sum())
    out["inflation"] = out["pr_auc_all"] - out["pr_auc_new"]
    return out


def step_holdout(con) -> None:
    fit_rows, check_rows = model.holdout_parts(train_rows(con))
    print(f"TRAIN holdout, no hubs: fit Sep 3-5 ({len(fit_rows):,} rows, {int(fit_rows['label'].sum()):,} positive, "
          f"weight {model.class_weight(fit_rows):.4f}); check Sep 6 ({len(check_rows):,} rows)")
    rows = []
    for n in LEAVES:
        for m in HOLDOUT_MIN_LEAF:
            b = model.fit(fit_rows, F, num_leaves=n, min_leaf=m, rounds=MAX_ROUNDS,
                          stop_rows=check_rows, stop_after=STOP_AFTER)
            rows.append({"num_leaves": n, "min_leaf": m, "best_round": b.best_iteration,
                         "weight": model.class_weight(fit_rows)} | holdout_check(b, F, fit_rows, check_rows))
            r = rows[-1]
            print(f"  leaves {n:2d} min leaf {m:4d}: round {r['best_round']:4d}  PR-AUC all {r['pr_auc_all']:.4f}  "
                  f"new only {r['pr_auc_new']:.4f}  inflation {r['inflation']:+.4f}  inside known {r['pr_auc_inside_known']:.4f}  "
                  f"top-100 found: known {r['found_100_known']:.1f} of {r['known_positives']}, new {r['found_100_new']:.1f} of {r['new_positives']}")
    table = pd.DataFrame(rows).assign(**stamp())
    write_csv(table, HOLDOUT_CSV, ["num_leaves", "min_leaf"])
    print(f"Saved {HOLDOUT_CSV.relative_to(ROOT).as_posix()}")


def step_freeze() -> None:
    if PLAN.exists():
        raise SystemExit(f"{PLAN.name} already exists: the plan is frozen and is never re-made")
    if not HOLDOUT_CSV.exists():
        raise SystemExit("run the holdout step first")
    plan = model.rule_h(pd.read_csv(HOLDOUT_CSV))
    plan |= {"frozen_on": str(date.today()), "rule": "docs/model_definition.md, rule H",
             "holdout_csv_sha256": hashlib.sha256(HOLDOUT_CSV.read_bytes()).hexdigest(),
             "learning_rate": model.LEARNING_RATE, "seed": model.SEED, "threads": model.THREADS,
             "class_weight": "negatives / positives of the fitting rows", "lightgbm": lgb.__version__}
    plan["grid"] = [list(s) for s in plan["grid"]]
    PLAN.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(plan, indent=2))


def load_plan() -> dict:
    if not PLAN.exists():
        raise SystemExit("no frozen plan: run holdout, then freeze, before touching validation")
    return json.loads(PLAN.read_text(encoding="utf-8"))


def validation_parts(con):
    truth = baselines.truth(con, "validation", **FILES)
    known = model.known_accounts(baselines.truth(con, "train", **FILES).query("day >= @model.LEARN_START"))
    return truth, features.load_features("validation", **SAVED), known


def step_tries(con, only: str | None) -> None:
    plan = load_plan()
    rows = train_rows(con)
    truth, val, known = validation_parts(con)
    grid = [tuple(s) for s in plan["grid"]]
    for n, m in grid:
        name = f"{n}/{m}"
        if only and name != only:
            continue
        rounds = plan["rounds"][name]
        scores = model.score(model.fit(rows, F, num_leaves=n, min_leaf=m, rounds=rounds), val, F)
        r = metrics.evaluate(truth, scores, known=known).set_index("view")
        entry = {"try": name, "num_leaves": n, "min_leaf": m, "rounds": rounds, "weight": model.class_weight(rows),
                 "pr_auc": r.loc["all", "pr_auc"], "pr_auc_low": r.loc["all", "pr_auc_low"],
                 "pr_auc_high": r.loc["all", "pr_auc_high"], "pr_auc_no_hubs": r.loc["no hubs", "pr_auc"],
                 "pr_auc_no_hubs_low": r.loc["no hubs", "pr_auc_low"], "pr_auc_no_hubs_high": r.loc["no hubs", "pr_auc_high"],
                 "pr_auc_new_no_hubs": r.loc["new accounts, no hubs", "pr_auc"], "recall_100": r.loc["all", "recall_100"],
                 "score_checksum": model.score_checksum(scores)[:16]} | stamp()
        write_csv(pd.DataFrame([entry]), TUNING_CSV, ["try"])
        print(f"try {name}: {rounds} rounds  PR-AUC {entry['pr_auc']:.4f} ({entry['pr_auc_low']:.4f}-{entry['pr_auc_high']:.4f})  "
              f"no hubs {entry['pr_auc_no_hubs']:.4f}  new accounts no hubs {entry['pr_auc_new_no_hubs']:.4f}  recall@100 {entry['recall_100']:.2%}")
    log = pd.read_csv(TUNING_CSV)
    if set(log["try"]) >= {f"{n}/{m}" for n, m in grid}:
        print("All 4 tries logged. Rule P picks leaves/min leaf =", model.rule_p(log[log["try"].isin([f"{n}/{m}" for n, m in grid])]))


def chosen_setting(plan: dict) -> tuple[int, int, int]:
    names = [f"{n}/{m}" for n, m in plan["grid"]]
    log = pd.read_csv(TUNING_CSV) if TUNING_CSV.exists() else pd.DataFrame(columns=["try"])
    if not set(names) <= set(log["try"]):
        raise SystemExit("not all 4 validation tries are logged yet")
    n, m = model.rule_p(log[log["try"].isin(names)])
    return n, m, plan["rounds"][f"{n}/{m}"]


def result_rows(run: str, kind: str, table: pd.DataFrame, split_checksum: str) -> pd.DataFrame:
    head = pd.DataFrame({"run": run, "kind": kind, "part": "validation", "split_checksum": split_checksum} | stamp(),
                        index=table.index)
    return pd.concat([head, table], axis=1).assign(notes=NOTE)


def step_final(con) -> None:
    plan = load_plan()
    n, m, rounds = chosen_setting(plan)
    rows = train_rows(con)
    truth, val, known = validation_parts(con)
    boosters = [model.fit(rows, F, num_leaves=n, min_leaf=m, rounds=rounds) for _ in range(2)]
    scores = [model.score(b, val, F) for b in boosters]
    sums = [model.score_checksum(s) for s in scores]
    print(f"final model: leaves {n}, min leaf {m}, {rounds} rounds. Two runs, score checksums:\n  {sums[0]}\n  {sums[1]}")
    if sums[0] != sums[1]:
        raise SystemExit("the two runs differ: not reproducible, stop")
    MODEL_FILE.parent.mkdir(exist_ok=True)
    boosters[0].save_model(str(MODEL_FILE))
    table = metrics.evaluate(truth, scores[0], known=known)
    split_checksum = splits.verify(**FILES)["account_days"][:16]
    write_csv(result_rows(f"tree {n}/{m} (all 40)", "model", table, split_checksum), RESULTS_CSV, ["run", "part", "view"])
    feature_parts = json.loads(Path(SAVED["manifest_path"]).read_text(encoding="utf-8"))["parts"]
    manifest = {"model_file": MODEL_FILE.relative_to(ROOT).as_posix() + " (gitignored)",
                "model_sha256": hashlib.sha256(MODEL_FILE.read_bytes()).hexdigest(),
                "validation_score_checksum": sums[0], "num_leaves": n, "min_leaf": m, "rounds": rounds,
                "class_weight": model.class_weight(rows), "learning_rows": len(rows),
                "learning_positives": int(rows["label"].sum()), "columns": F,
                "f1_cutoff": float(table.loc[table["view"] == "all", "f1_cutoff"].iloc[0]),
                "f1_cutoff_note": "chosen on validation (pooled Sep 7-8), frozen for the test",
                "split_checksum": split_checksum,
                "feature_checksums": {p: feature_parts[p]["checksum"] for p in ("train", "validation")},
                "lightgbm": lgb.__version__, "params": model.BASE_PARAMS}
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(table.set_index("view")[["rows", "positives", "pr_auc", "pr_auc_low", "pr_auc_high", "f1",
                                   "recall_50", "ceiling_50", "recall_100", "ceiling_100", "recall_200", "ceiling_200"]]
          .to_string(float_format=lambda x: f"{x:.4f}"))


def step_ablations(con, only: str | None) -> None:
    plan = load_plan()
    n, m, rounds = chosen_setting(plan)
    rows = train_rows(con)
    fit_rows, check_rows = model.holdout_parts(rows)
    truth, val, known = validation_parts(con)
    split_checksum = splits.verify(**FILES)["account_days"][:16]
    for name, columns in ABLATIONS.items():
        if only and not name.startswith(only):
            continue
        h = holdout_check(model.fit(fit_rows, columns, num_leaves=n, min_leaf=m, rounds=rounds),
                          columns, fit_rows, check_rows)
        scores = model.score(model.fit(rows, columns, num_leaves=n, min_leaf=m, rounds=rounds), val, columns)
        table = metrics.evaluate(truth, scores, known=known)
        write_csv(result_rows(f"tree ablation {name}", "ablation", table, split_checksum), RESULTS_CSV,
                  ["run", "part", "view"])
        v = table.set_index("view")
        entry = {"ablation": name, "columns": len(columns), "setting": f"{n}/{m}", "rounds": rounds,
                 "holdout_pr_auc_all": h["pr_auc_all"], "holdout_pr_auc_new": h["pr_auc_new"],
                 "validation_pr_auc": v.loc["all", "pr_auc"], "validation_pr_auc_low": v.loc["all", "pr_auc_low"],
                 "validation_pr_auc_high": v.loc["all", "pr_auc_high"],
                 "validation_pr_auc_no_hubs": v.loc["no hubs", "pr_auc"],
                 "validation_pr_auc_new_no_hubs": v.loc["new accounts, no hubs", "pr_auc"],
                 "validation_recall_100": v.loc["all", "recall_100"]} | stamp()
        write_csv(pd.DataFrame([entry]), ABLATION_CSV, ["ablation"])
        print(f"{name:26s} ({len(columns)} cols)  TRAIN holdout: all {h['pr_auc_all']:.4f} new {h['pr_auc_new']:.4f}   "
              f"validation: {entry['validation_pr_auc']:.4f} ({entry['validation_pr_auc_low']:.4f}-{entry['validation_pr_auc_high']:.4f}) "
              f"no hubs {entry['validation_pr_auc_no_hubs']:.4f} new no hubs {entry['validation_pr_auc_new_no_hubs']:.4f}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["holdout", "freeze", "tries", "final", "ablations"])
    p.add_argument("--only", help="tries: one setting such as 15/200; ablations: a letter such as B")
    a = p.parse_args(argv)
    if a.step == "freeze":
        step_freeze()
        return 0
    con = db.connect(ROOT / "data" / "mulewatch.duckdb", read_only=True)
    {"holdout": lambda: step_holdout(con), "tries": lambda: step_tries(con, a.only),
     "final": lambda: step_final(con), "ablations": lambda: step_ablations(con, a.only)}[a.step]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
