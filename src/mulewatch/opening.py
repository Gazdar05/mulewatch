"""The one scoring run of the HI-Medium test days (docs/hi_medium_recipe.md), written so that it can be rehearsed.

Every function takes a sealed.Plan. The rehearsal uses a plan whose "test days" are the set-up days Sep 9-11, so the
same code can be checked against numbers that are already saved. Nothing here chooses anything.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mulewatch import compare, db, folds, labels, metrics, rings, sealed

RECIPES = ("tree", "partner", "gnn")
PAIRS = (("partner", "tree"), ("gnn", "partner"), ("gnn", "tree"))
DAYS_TO_WIN = 4 / 5  # "at least 4 of 5 days"


def unseal(con, csv_path, patterns_path, plan: sealed.Plan) -> int:
    """Labels of the test days, laid over the sealed database as temporary views. The database file is not changed, and
    labels it may hold for these days are ignored. Later days stay empty, whatever the database holds. Refused unless the opening is logged. Returns the number of rows."""
    for day in plan.days("test"):
        plan.check(day)
    base = f'"{con.execute("SELECT current_database()").fetchone()[0]}".main'
    db.run(con, "opened_labels", csv_path=str(csv_path), first=plan.test[0], end=str(plan.test_end))
    span = f"ts >= TIMESTAMP '{plan.test[0]}' AND ts < TIMESTAMP '{plan.test_end}'"
    want = con.execute(f"SELECT count(*) FROM {base}.transactions WHERE {span}").fetchone()[0]
    same, known = con.execute(f"SELECT count(*), count(o.is_laundering) FROM {base}.transactions t JOIN opened_rows o USING (row_id) "
                              "WHERE t.ts = o.ts AND t.amount_paid = o.amount_paid").fetchone()
    got = con.execute("SELECT count(*) FROM opened_rows").fetchone()[0]
    if not want == same == known == got:
        raise ValueError(f"the opened labels do not fit the database: {want} transfers, {got} opened, {same} the same, {known} with a label")
    con.execute(f"CREATE OR REPLACE TEMP VIEW transactions AS SELECT t.* REPLACE (CASE WHEN t.ts >= TIMESTAMP '{plan.test[0]}' "
                f"THEN o.is_laundering ELSE t.is_laundering END AS is_laundering) FROM {base}.transactions t LEFT JOIN opened_rows o USING (row_id)")
    con.register("opened_tag_frame", labels.laundering_tags(con, patterns_path))
    con.execute("CREATE OR REPLACE TEMP TABLE opened_tags AS SELECT * FROM opened_tag_frame")
    con.unregister("opened_tag_frame")
    con.execute(f"""CREATE OR REPLACE TEMP VIEW transaction_labels AS SELECT t.* REPLACE (
        CASE WHEN t.ts >= TIMESTAMP '{plan.test[0]}' THEN o.is_laundering ELSE t.label END AS label,
        CASE WHEN t.ts < TIMESTAMP '{plan.test[0]}' THEN t.typology
             WHEN o.is_laundering = 1 THEN coalesce(g.typology, 'UNLISTED') END AS typology)
        FROM {base}.transaction_labels t LEFT JOIN opened_rows o USING (row_id) LEFT JOIN opened_tags g ON g.row_id = t.row_id""")
    return int(got)


def tag_truth(truth: pd.DataFrame, links: pd.DataFrame, hubs) -> pd.DataFrame:
    """All test days together, with is_hub, under_way (its laundering attempt began on an earlier day) and ring. A ring that
    is active on several of the days is one ring. links: rings.laundering_links up to the end of the last day."""
    out = truth.reset_index(drop=True).copy()
    if out["label"].isna().any():
        raise sealed.Sealed("empty labels")
    hubs = set(hubs)
    out["label"], out["is_hub"], out["under_way"] = out["label"].astype(int), out["node_id"].isin(hubs), False
    for day, rows in out.groupby("day"):
        old = links[(links["day"] == day) & (links["started"] < day)]
        out.loc[rows.index, "under_way"] = (rows["label"] == 1) & rows["node_id"].isin(set(old["from_node"]) | set(old["to_node"]))
    nodes = np.unique(out["node_id"].to_numpy())
    ring = rings.ring_ids(nodes, links[links["day"].isin(out["day"].unique())], hubs)
    out["ring"] = out["node_id"].map(pd.Series(ring.to_numpy(), index=nodes)).to_numpy()
    return out


def day_report(truth: pd.DataFrame, scores: pd.DataFrame, cutoff: float) -> dict:
    """One recipe, seed and day: everything the recipe says is reported, except the ranges."""
    m = folds.measure(truth, scores, draws=0)
    f = metrics.join_scores(truth, scores)
    y, s = f["label"].to_numpy(), f["score"].to_numpy(dtype=float)
    m |= {"f1": metrics.f1_at(y, s, cutoff), "f1_cutoff": cutoff, "flagged_at_cutoff": int((s >= cutoff).sum())}
    positive = f["label"] == 1
    groups = {"listed": positive & f["listed"], "unlisted": positive & ~f["listed"],
              "under_way": positive & f["under_way"], "new": positive & ~f["under_way"]}
    for name, k in (("100", folds.FIXED_BUDGET), *((f"{p}_per_10k", folds.scaled_budget(len(f), p)) for p in folds.PER_10K)):
        chance = metrics._chance_on_list(s, k)
        for g, rows in groups.items():
            m[f"positives_{g}"] = int(rows.sum())
            m[f"recall_{name}_{g}"] = float(chance[rows.to_numpy()].sum() / rows.sum()) if rows.any() else float("nan")
    return m


def daily_range(truth: pd.DataFrame, frames: list, draws: int = metrics.DRAWS, seed: int = metrics.SEED) -> pd.DataFrame:
    """PR-AUC of one recipe (its seeds averaged) per day and as the plain average of the days, with the middle 95% of
    re-draws of whole rings. The same draws as compare.daily_difference."""
    days = sorted(truth["day"].unique())
    codes, units = pd.factorize(truth["ring"])
    y, at = truth["label"].to_numpy(dtype=float), [np.flatnonzero(truth["day"] == d) for d in days]
    key = truth[["node_id", "day"]].reset_index(drop=True)
    columns = [key.merge(metrics.join_scores(truth, f)[["node_id", "day", "score"]], on=["node_id", "day"])["score"].to_numpy() for f in frames]
    ranked = [[metrics._Ranking(s[m]) for s in columns] for m in at]

    def values(w):
        d = np.array([np.mean([metrics._average_precision(r.cumulative((w * y)[m]), r.cumulative(w[m])) for r in seeds]) for m, seeds in zip(at, ranked)])
        return np.append(d, d.mean())

    rng = np.random.default_rng(seed)
    drawn = np.array([values(np.bincount(rng.integers(0, len(units), len(units)), minlength=len(units))[codes].astype(float)) for _ in range(draws)])
    low, high = np.nanpercentile(drawn, [2.5, 97.5], axis=0)
    names = [str(pd.Timestamp(d).date()) for d in days] + ["all days"]
    return pd.DataFrame({"day": names, "pr_auc": values(np.ones(len(truth))), "low": low, "high": high})


def clearly_beats(difference: pd.DataFrame) -> bool:
    """The range of the average daily difference is above 0, and the first recipe wins on at least 4 of 5 days."""
    days = difference[difference["day"] != "all days"]
    total = difference[difference["day"] == "all days"].iloc[0]
    return bool(total["low"] > 0 and (days["difference"] > 0).sum() >= DAYS_TO_WIN * len(days) - 1e-9)


def headline(differences: dict[tuple[str, str], pd.DataFrame]) -> dict:
    """The frozen headline rule. differences: {(a, b): compare.daily_difference(a minus b)} for PAIRS."""
    tree = "partner" if clearly_beats(differences["partner", "tree"]) else "tree"
    if clearly_beats(differences["gnn", "partner"]) and (tree == "partner" or clearly_beats(differences["gnn", "tree"])):
        return {"tree_candidate": tree, "headline": "gnn", "wording": "the GNN clearly beats the tree"}
    total = differences["gnn", tree].set_index("day").loc["all days"]
    return {"tree_candidate": tree, "headline": tree, "wording": "the tree is clearly higher" if total["high"] < 0 else "no clear difference"}


def report(truth: pd.DataFrame, scores: dict[str, dict[int, pd.DataFrame]], cutoffs: dict[str, dict[int, float]],
           draws: int = metrics.DRAWS) -> dict:
    """Every table of the opening, computed together. truth: tag_truth(...). scores: {recipe: {seed: all days}}."""
    if set(scores) != set(RECIPES) or any(set(scores[r]) != set(cutoffs[r]) for r in RECIPES):
        raise ValueError("every recipe needs its scores and a frozen cut-off for the same seeds")
    rows = [{"recipe": r, "seed": s, "day": str(pd.Timestamp(d).date())} | day_report(t, frame[frame["day"] == d], cutoffs[r][s])
            for r in RECIPES for s, frame in sorted(scores[r].items()) for d, t in truth.groupby("day")]
    lists = {r: [f for _, f in sorted(scores[r].items())] for r in RECIPES}
    ranges = pd.concat([daily_range(truth, lists[r], draws).assign(recipe=r) for r in RECIPES], ignore_index=True)
    differences = {(a, b): compare.daily_difference(truth, lists[a], lists[b], draws=draws) for a, b in PAIRS}
    table = pd.concat([d.assign(pair=f"{a} minus {b}") for (a, b), d in differences.items()], ignore_index=True)
    return {"runs": pd.DataFrame(rows), "ranges": ranges, "differences": table, "headline": headline(differences)}
