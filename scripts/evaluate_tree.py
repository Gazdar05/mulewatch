"""Day 10: checks and breakdowns of the frozen Day 9 tree. Rules: docs/model_definition.md, "Day 10 checks".

Nothing here retrains the model for a better score. Run each step on its own:
  .venv/Scripts/python scripts/evaluate_tree.py shuffle      TRAIN only: shuffled labels, 5 seeds (stop rule)
  .venv/Scripts/python scripts/evaluate_tree.py calendar     TRAIN only: fit earlier days, score the next
  .venv/Scripts/python scripts/evaluate_tree.py holdout      TRAIN only: ablations 12a/12b, exact lookup, depth-3 tree
  .venv/Scripts/python scripts/evaluate_tree.py ach          ablation G without ACH columns (holdout and validation)
  .venv/Scripts/python scripts/evaluate_tree.py importance --day 2022-09-03   (each of Sep 3-8), then without --day
  .venv/Scripts/python scripts/evaluate_tree.py breakdown    validation: pattern types, payment formats, budget curve
There is deliberately no way to score the test or stress parts here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_tree as tt  # noqa: E402
from mulewatch import db, features, metrics, model, report  # noqa: E402

RES = ROOT / "docs" / "results"
CHECKS_CSV = RES / "day10_checks.csv"
F = tt.F
ACH = ["ach_out", "ach_in", "ach_share", "max_usd_ach", "prev_ach_count"]
NEW_PARTNER = ["new_partners", "new_partner_share"]
LOOK_BACK = NEW_PARTNER + ["prev_out_count", "prev_in_count", "prev_partners", "prev_ach_count", "prev_usd_out",
                           "prev_usd_in", "best_match_3d", "match_gap_minutes", "in_partners_3d",
                           "two_way_partners_3d", "max_shared_middles_in", "cycles3_3d"]
SEEDS = (1, 2, 3, 4, 5)
CALENDAR = [(["2022-09-03"], "2022-09-04"), (["2022-09-03", "2022-09-04"], "2022-09-05"),
            (["2022-09-03", "2022-09-04", "2022-09-05"], "2022-09-06"), (["2022-09-05"], "2022-09-06")]


def frozen() -> tuple[int, int, int]:
    m = json.loads(tt.MANIFEST.read_text(encoding="utf-8"))
    if hashlib.sha256(tt.MODEL_FILE.read_bytes()).hexdigest() != m["model_sha256"]:
        raise SystemExit("the saved model file differs from docs/model_manifest.json: stop")
    return m["num_leaves"], m["min_leaf"], m["rounds"]


def record(check: str, columns: list[str], fit_days: str, score_day: str, h: dict, **extra) -> None:
    entry = {"check": check, "columns": len(columns), "fit_days": fit_days, "score_day": score_day,
             "rows": h["rows"], "positives": h["positives"], "base_rate": h["positives"] / h["rows"],
             "pr_auc_all": h["pr_auc_all"], "pr_auc_new": h.get("pr_auc_new", np.nan)} | extra | tt.stamp()
    tt.write_csv(pd.DataFrame([entry]), CHECKS_CSV, ["check"])
    print(f"{check:42s} cols {len(columns):2d}  fit {fit_days:12s} -> {score_day}:  PR-AUC {entry['pr_auc_all']:.4f}"
          f"  new {entry['pr_auc_new']:.4f}  base {entry['base_rate']:.5f}" + "".join(f"  {k} {v}" for k, v in extra.items()))


def step_shuffle(con) -> None:
    n, m, r = frozen()
    fit_rows, check_rows = model.holdout_parts(tt.train_rows(con))
    base = check_rows["label"].mean()
    worst = 0.0
    for seed in SEEDS:
        b = model.fit(model.shuffled_labels(fit_rows, seed), F, num_leaves=n, min_leaf=m, rounds=r)
        h = tt.holdout_check(b, F, fit_rows, check_rows)
        worst = max(worst, h["pr_auc_all"])
        record(f"11 shuffled labels, seed {seed}", F, "Sep 3-5", "Sep 6", h, times_base=round(h["pr_auc_all"] / base, 3))
    verdict = "LEAK SUSPECTED: STOP and tell Zayyan" if worst > 2 * base else "no leak signal"
    print(f"highest PR-AUC {worst:.5f} against the stop line {2 * base:.5f} (twice the base rate): {verdict}")


def step_calendar(con) -> None:
    n, m, r = frozen()
    rows = tt.train_rows(con)
    for fit_days, day in CALENDAR:
        fit_rows = rows[rows["day"].isin(pd.to_datetime(fit_days))]
        check_rows = rows[rows["day"] == pd.Timestamp(day)].reset_index(drop=True)
        label = "+".join(d[-2:] for d in fit_days)
        for name, cols in [("all 40", F), ("Day 6 only", list(features.DAY6_FEATURES))]:
            b = model.fit(fit_rows, cols, num_leaves=n, min_leaf=m, rounds=r)
            h = tt.holdout_check(b, cols, fit_rows, check_rows)
            record(f"7a calendar Sep {label} -> {day[-2:]}, {name}", cols, f"Sep {label}", f"Sep {day[-2:]}", h,
                   fit_positives=int(fit_rows["label"].sum()))


def step_holdout(con) -> None:
    n, m, r = frozen()
    fit_rows, check_rows = model.holdout_parts(tt.train_rows(con))
    for check, cols in [("12a without new-partner columns", [c for c in F if c not in NEW_PARTNER]),
                        ("12b without any look-back column", [c for c in F if c not in LOOK_BACK])]:
        print(f"{check}: removed {sorted(set(F) - set(cols))}")
        b = model.fit(fit_rows, cols, num_leaves=n, min_leaf=m, rounds=r)
        record(check, cols, "Sep 3-5", "Sep 6", tt.holdout_check(b, cols, fit_rows, check_rows))
    # 13a: exact lookup, no model
    s = model.exact_lookup_scores(fit_rows, check_rows, F)
    known = check_rows["node_id"].isin(model.known_accounts(fit_rows)).to_numpy()
    y = check_rows["label"].to_numpy()
    matched = pd.Series(pd.util.hash_pandas_object(check_rows[F].astype("float64").fillna(-9e18), index=False).to_numpy()).isin(
        set(pd.util.hash_pandas_object(fit_rows[F].astype("float64").fillna(-9e18), index=False).to_numpy())).to_numpy()
    h = {"rows": len(y), "positives": int(y.sum()), "pr_auc_all": metrics.pr_auc(y, s), "pr_auc_new": metrics.pr_auc(y[~known], s[~known])}
    record("13a exact lookup (no model)", F, "Sep 3-5", "Sep 6", h, rows_matched_pct=round(100 * matched.mean(), 2),
           positives_matched=int(y[matched].sum()), positives_matched_and_scored_above_0=int(((s > 0) & (y == 1)).sum()))
    # 13b: depth-3 tree, rounds stopped on Sep 6 (TRAIN)
    b = model.fit(fit_rows, F, num_leaves=8, min_leaf=m, rounds=tt.MAX_ROUNDS, stop_rows=check_rows,
                  stop_after=tt.STOP_AFTER, max_depth=3)
    record("13b depth-3 tree", F, "Sep 3-5", "Sep 6", tt.holdout_check(b, F, fit_rows, check_rows), best_round=b.best_iteration)


def step_ach(con) -> None:
    tt.ABLATIONS["G without ACH columns"] = [c for c in F if c not in ACH]
    print("removed:", ACH)
    tt.step_ablations(con, "G")


IMPORTANCE_DAYS = ("2022-09-03", "2022-09-04", "2022-09-05", "2022-09-06", "2022-09-07", "2022-09-08")


def step_importance(con, day: str | None) -> None:
    """Per-row contributions are slow (about 0.5 ms a row), so each day runs on its own and saves
    its sums; without --day the saved days are combined. Every row is used: no sampling."""
    frozen()
    b = lgb.Booster(model_file=str(tt.MODEL_FILE))
    by_day = RES / "importance_by_day.csv"
    if day:
        part = "train" if day <= model.LEARN_END else "validation"
        frame = tt.train_rows(con) if part == "train" else tt.validation_parts(con)[1]
        frame = frame[frame["day"] == pd.Timestamp(day)]
        contrib = b.predict(frame[F].to_numpy("float64"), pred_contrib=True)[:, :-1]  # last column is the bias
        entry = pd.DataFrame({"day": day, "part": part, "rows": len(frame), "column": F,
                              "sum_abs_contrib": np.abs(contrib).sum(axis=0)})
        tt.write_csv(entry, by_day, ["day", "column"])
        print(f"{day} ({part}): {len(frame):,} rows done")
        return
    t = pd.read_csv(by_day)
    missing = set(IMPORTANCE_DAYS) - set(t["day"])
    if missing:
        raise SystemExit(f"run --day for {sorted(missing)} first")
    gain = pd.Series(b.feature_importance("gain"), index=F)
    out = pd.DataFrame({"column": F, "gain_share": (gain / gain.sum()).to_numpy()})
    for part in ("train", "validation"):
        s = t[t["part"] == part].groupby("column")["sum_abs_contrib"].sum().reindex(F)
        out[f"contrib_share_{part}"] = (s / s.sum()).to_numpy()
    out = out.sort_values("gain_share", ascending=False).reset_index(drop=True)
    out.to_csv(RES / "importance.csv", index=False, float_format="%.6g", lineterminator="\n")
    print(out.head(12).to_string(index=False, float_format=lambda x: f"{100 * x:.1f}%"))
    print("never used:", list(out.loc[out.gain_share == 0, "column"]))


def step_breakdown(con) -> None:
    frozen()
    b = lgb.Booster(model_file=str(tt.MODEL_FILE))
    truth, val, known = tt.validation_parts(con)
    frame = metrics.join_scores(truth, model.score(b, val, F, raw=True))
    prob = metrics.join_scores(truth, model.score(b, val, F))
    same_order = bool((frame["score"].rank(method="min") == prob["score"].rank(method="min")).all())
    print(f"raw scores rank exactly like probabilities: {same_order}; ties at probability 1.0: {int((prob['score'] >= 1.0).sum())}")
    tags = report.positive_tags(con, "validation", **tt.FILES)
    is_known = frame["node_id"].isin(known)
    views = {"all": frame, "no hubs": frame[~frame["is_hub"]], "new accounts": frame[~is_known]}
    for day, d in frame.groupby("day"):
        views[str(pd.Timestamp(day).date())] = d
    for by, path in [("typology", RES / "pattern_breakdown.csv"), ("payment_format", RES / "format_breakdown.csv")]:
        parts = [report.found_by(v.reset_index(drop=True), tags, by, ks=report.CURVE_KS).assign(view=name) for name, v in views.items()]
        known_part = report.found_by(frame, tags[tags["node_id"].isin(known)], by, ks=report.CURVE_KS).assign(view="known accounts (full list)")
        t = pd.concat(parts + [known_part], ignore_index=True)
        t.to_csv(path, index=False, float_format="%.6g", lineterminator="\n")
        print(f"\n{by}, view 'all', share found at 100 a day:")
        print(t[t.view == "all"][[by, "positives", "share_100", "share_1000"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    curve = report.budget_curve(frame, known=known)
    curve.to_csv(RES / "budget_curve.csv", index=False, float_format="%.6g", lineterminator="\n")
    a = curve[curve.view == "all"].set_index("k")
    print("\nbudget curve, all:")
    print(a[["alerts", "hits", "precision", "recall", "ceiling", "recall_listed", "recall_unlisted"]].to_string(float_format=lambda x: f"{x:.4f}"))
    day9 = pd.read_csv(tt.RESULTS_CSV).query("run == 'tree 15/200 (all 40)' and view == 'all'").iloc[0]
    print(f"\nhits at 100 a day: raw-score ranking {a.loc[100, 'hits']:.1f}, Day 9 probability ranking {day9['hits_100']:.1f}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["shuffle", "calendar", "holdout", "ach", "importance", "breakdown"])
    p.add_argument("--day", help="importance: one day, such as 2022-09-03")
    a = p.parse_args(argv)
    con = db.connect(ROOT / "data" / "mulewatch.duckdb", read_only=True)
    {"shuffle": step_shuffle, "calendar": step_calendar, "holdout": step_holdout, "ach": step_ach,
     "importance": lambda c: step_importance(c, a.day), "breakdown": step_breakdown}[a.step](con)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
