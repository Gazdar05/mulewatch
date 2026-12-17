"""Explainer: a dense alert-budget curve and the precision-recall curve of the frozen tree.

Reporting only, like Day 10: the frozen model (models/tree_day9.txt) scores the validation days
(Sep 7-8) once; nothing is fitted, nothing is chosen. The read is row 8 of
docs/validation_use_log.md. Only totals are written, never an account row:

  docs/results/explainer_curve.csv  view, k, alerts, positives, hits, precision, recall, ceiling,
                                    recall_listed, recall_unlisted (k = alerts per day)
  docs/results/explainer_pr.csv     pooled over both days, one point per group of equal scores holding a
                                    positive: rank, precision, recall (its step area is the PR-AUC)

Before writing, it checks itself against the official numbers: the 7 saved budgets in
docs/results/budget_curve.csv and the tree's PR-AUC in docs/results/results.csv.

Run:  .venv/Scripts/python -I scripts/build_explainer_curve.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from mulewatch import metrics  # noqa: E402

RES = ROOT / "docs" / "results"
KS = tuple(range(1, 201)) + tuple(range(210, 1001, 10)) + tuple(range(1050, 5001, 50))
VIEWS = ("all", "no hubs", "new accounts")


def curve(frame: pd.DataFrame, ks=KS, view: str = "all") -> pd.DataFrame:
    """Per-day top-k lists: the same numbers as report.budget_curve, for many k at once.

    Ties follow the official rule (metrics._hits_in_top): tied accounts share the last places.
    """
    ks = np.asarray(ks)
    hits, hits_listed, alerts, best = (np.zeros(len(ks)) for _ in range(4))
    for _, d in frame.groupby("day"):
        y = d["label"].to_numpy() == 1
        listed = d["listed"].to_numpy().astype(bool)
        r = metrics._Ranking(d["score"].to_numpy())
        flagged = r.cumulative(np.ones(len(d)))
        h, hl = r.cumulative(y), r.cumulative(y & listed)
        top = np.minimum(ks, len(d))
        hits += [metrics._hits_in_top(h, flagged, int(k)) for k in ks]
        hits_listed += [metrics._hits_in_top(hl, flagged, int(k)) for k in ks]
        alerts += top
        best += np.minimum(top, y.sum())
    y_all = frame["label"].to_numpy() == 1
    listed_all = frame["listed"].to_numpy().astype(bool)
    pos, pos_listed = y_all.sum(), (y_all & listed_all).sum()
    pos_unlisted = pos - pos_listed
    return pd.DataFrame({
        "view": view, "k": ks, "alerts": alerts.astype(int), "positives": int(pos), "hits": hits,
        "precision": hits / alerts, "recall": hits / pos, "ceiling": best / pos,
        "recall_listed": hits_listed / pos_listed if pos_listed else np.nan,
        "recall_unlisted": (hits - hits_listed) / pos_unlisted if pos_unlisted else np.nan})


def pr_points(frame: pd.DataFrame) -> pd.DataFrame:
    """Pooled ranking, read at the end of each group of equal scores where a positive is found.

    The step area of these points is exactly metrics.pr_auc (average precision).
    """
    r = metrics._Ranking(frame["score"].to_numpy())
    flagged = r.cumulative(np.ones(len(frame)))
    hits = r.cumulative(frame["label"].to_numpy() == 1)
    keep = np.diff(hits, prepend=0.0) > 0
    return pd.DataFrame({"rank": flagged[keep].astype(int), "precision": hits[keep] / flagged[keep],
                         "recall": hits[keep] / hits[-1]})


def main() -> int:
    import evaluate_tree as et
    import lightgbm as lgb

    from mulewatch import db, model

    tt = et.tt
    et.frozen()
    con = db.connect(ROOT / "data" / "mulewatch.duckdb", read_only=True)
    booster = lgb.Booster(model_file=str(tt.MODEL_FILE))
    truth, val, known = tt.validation_parts(con)
    frame = metrics.join_scores(truth, model.score(booster, val, et.F, raw=True))
    views = {"all": frame, "no hubs": frame[~frame["is_hub"]], "new accounts": frame[~frame["node_id"].isin(known)]}
    table = pd.concat([curve(v, KS, name) for name, v in views.items()], ignore_index=True)

    saved = pd.read_csv(RES / "budget_curve.csv")
    for name in VIEWS:
        s = saved[saved.view == name].set_index("k")
        m = table[table.view == name].set_index("k").loc[s.index]
        for col in ["alerts", "hits", "precision", "recall", "ceiling"]:
            if not np.allclose(m[col], s[col], rtol=1e-5):
                raise SystemExit(f"{name} {col} disagrees with budget_curve.csv: not written")
    pr = pr_points(frame)
    area = float(np.sum(np.diff(np.r_[0.0, pr["recall"]]) * pr["precision"]))
    official = pd.read_csv(RES / "results.csv").query("run == 'tree 15/200 (all 40)' and view == 'all'")["pr_auc"].iloc[0]
    if abs(area - official) > 5e-5:
        raise SystemExit(f"PR-AUC from the curve {area:.5f} disagrees with results.csv {official:.5f}: not written")

    table.to_csv(RES / "explainer_curve.csv", index=False, float_format="%.6g", lineterminator="\n")
    pr.to_csv(RES / "explainer_pr.csv", index=False, float_format="%.6g", lineterminator="\n")
    print(f"budget curve: {len(table)} rows, agrees with the 7 saved budgets in {len(VIEWS)} views")
    print(f"PR curve: {len(pr)} points, area {area:.4f} = results.csv {official:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
