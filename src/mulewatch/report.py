"""Day 10: reporting breakdowns of any scorer (rules, tree, later the GNN), on validation only.

Pattern type (typology) and payment format are REPORTING tags. They are read here, after scoring,
to say which positives were found; no model ever receives them (tests/test_model.py checks that
scores ignore them). Every function goes through splits.load_split, so test and stress refuse.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mulewatch import db, metrics, splits

CURVE_KS = (50, 100, 200, 500, 1000, 2000, 5000)  # alerts per day


def positive_tags(con, part: str = "validation", **load) -> pd.DataFrame:
    """node_id, day, typology, payment_format: one row per distinct tag of a positive account-day."""
    wanted = splits.load_split(part, **load)["account_days"]
    con.register("wanted_account_days", wanted)
    try:
        out = db.run(con, "report_positive_tags")
    finally:
        con.unregister("wanted_account_days")
    out["day"] = pd.to_datetime(out["day"])
    return out


def on_list(frame: pd.DataFrame, k: int) -> pd.Series:
    """Per row, the chance of being among the day's k highest scores (tied rows share places)."""
    parts = [pd.Series(metrics._chance_on_list(d["score"], k), index=d.index) for _, d in frame.groupby("day")]
    return pd.concat(parts).reindex(frame.index)


def found_by(frame: pd.DataFrame, tags: pd.DataFrame, by: str, ks=metrics.KS) -> pd.DataFrame:
    """Per group in tags[by]: positives, and how many of them are on the daily list of k.

    A positive account-day that touches two groups counts once in each (so the groups can add up
    to more than the positives). Tags of negative rows are ignored.
    """
    pos = frame[frame["label"] == 1]
    lists = pd.DataFrame({k: on_list(frame, k).loc[pos.index] for k in ks})
    lists[["node_id", "day"]] = pos[["node_id", "day"]]
    pairs = tags[["node_id", "day", by]].drop_duplicates().merge(lists, on=["node_id", "day"])
    if pairs.empty:
        return pd.DataFrame(columns=[by, "positives"] + [f"found_{k}" for k in ks] + [f"share_{k}" for k in ks])
    out = pairs.groupby(by).agg(positives=(by, "size"), **{f"found_{k}": (k, "sum") for k in ks}).reset_index()
    for k in ks:
        out[f"share_{k}"] = out[f"found_{k}"] / out["positives"]
    return out.sort_values("positives", ascending=False).reset_index(drop=True)


def _curve_view(frame: pd.DataFrame, view: str, ks) -> list[dict]:
    rows, y = [], frame["label"].to_numpy() == 1
    listed = frame["listed"].to_numpy().astype(bool)
    for k in ks:
        chance = on_list(frame, k).to_numpy()
        per_day = frame.assign(_y=y).groupby("day").agg(n=("_y", "size"), p=("_y", "sum"))
        alerts = int(np.minimum(k, per_day["n"]).sum())
        best = float(np.minimum(np.minimum(k, per_day["n"]), per_day["p"]).sum())
        hits, positives = float(chance[y].sum()), int(y.sum())
        rows.append({"view": view, "k": k, "alerts": alerts, "positives": positives, "hits": hits,
                     "precision": hits / alerts if alerts else np.nan,
                     "recall": hits / positives if positives else np.nan,
                     "ceiling": best / positives if positives else np.nan,
                     "recall_listed": chance[y & listed].sum() / (y & listed).sum() if (y & listed).any() else np.nan,
                     "recall_unlisted": chance[y & ~listed].sum() / (y & ~listed).sum() if (y & ~listed).any() else np.nan})
    return rows


def budget_curve(frame: pd.DataFrame, ks=CURVE_KS, known=None) -> pd.DataFrame:
    """Hits, precision, recall and ceiling at each daily budget, in every reporting view.

    frame: node_id, day, label, is_hub, listed, score. Views: all, no hubs (list refilled), each
    day, and with `known` (accounts positive in the learning days) new accounts with and without
    hubs (lists refilled), plus the recall of known and of new positives on the full list.
    """
    rows = _curve_view(frame, "all", ks) + _curve_view(frame[~frame["is_hub"]], "no hubs", ks)
    for day, d in frame.groupby("day"):
        rows += _curve_view(d, str(pd.Timestamp(day).date()), ks)
    if known is not None:
        is_known = frame["node_id"].isin(set(known))
        new = frame[~is_known]
        rows += _curve_view(new, "new accounts", ks) + _curve_view(new[~new["is_hub"]], "new accounts, no hubs", ks)
        y = frame["label"] == 1
        for name, mask in [("known positives", y & is_known), ("new positives", y & ~is_known)]:
            for k in ks:
                rows.append({"view": name, "k": k, "positives": int(mask.sum()),
                             "hits": float(on_list(frame, k)[mask].sum()),
                             "recall": float(on_list(frame, k)[mask].sum() / mask.sum()) if mask.any() else np.nan})
    return pd.DataFrame(rows)


def breakdowns(frame: pd.DataFrame, tags: pd.DataFrame, known) -> dict[str, pd.DataFrame]:
    """The three Day 10 reporting tables of one scorer: pattern_breakdown, format_breakdown, budget_curve.

    Same views and columns as the tree's files, so two models can be put side by side.
    frame: metrics.join_scores output; tags: positive_tags output; known: accounts positive in the learning days.
    """
    known = set(known)
    views = {"all": frame, "no hubs": frame[~frame["is_hub"]], "new accounts": frame[~frame["node_id"].isin(known)]}
    views |= {str(pd.Timestamp(day).date()): d for day, d in frame.groupby("day")}
    out = {}
    for by, name in (("typology", "pattern_breakdown"), ("payment_format", "format_breakdown")):
        parts = [found_by(v.reset_index(drop=True), tags, by, ks=CURVE_KS).assign(view=n) for n, v in views.items()]
        parts.append(found_by(frame, tags[tags["node_id"].isin(known)], by, ks=CURVE_KS)
                     .assign(view="known accounts (full list)"))
        out[name] = pd.concat(parts, ignore_index=True)
    out["budget_curve"] = budget_curve(frame, known=known)
    return out
