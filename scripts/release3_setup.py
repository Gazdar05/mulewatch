"""Release 3, steps A to C, on HI-Medium Sep 3-11 only (never Sep 12-16). Exploration on days that already chose settings: not results.

  python scripts/release3_setup.py ceiling   what is missed, and can it be told from look-alike normal accounts? (docs/ceiling_definition.md)
  python scripts/release3_setup.py cases     alerts grouped into cases (docs/cases_definition.md)
  python scripts/release3_setup.py blend     the average and the second look (docs/blend_definition.md)
Uses the saved scores of the frozen release 2 models. Writes docs/results/release3_*.csv.
"""

import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

import hi_medium_trees as hm
from hi_medium_freeze import saved_scores
from mulewatch import blend, cases, ceiling, compare, db, folds, graph, metrics, opening, rings, trees

SETUP, LEARN = hm.PLAN.days("setup"), hm.PLAN.days("learn")
LENGTH, SEEDS, PER_10K, WEIGHT = {"partner": 600, "gnn": 20}, (0, 1, 2), 50, 0.5
COLUMNS = hm.COLUMNS["partner"]


def save(t: pd.DataFrame, name: str) -> pd.DataFrame:
    t.to_csv(hm.RES / f"release3_{name}.csv", index=False, float_format="%.6g", lineterminator="\n")
    return t


def frames(recipe: str) -> list[pd.DataFrame]:
    """One table per seed, all set-up days."""
    return [pd.concat([saved_scores(recipe, LENGTH[recipe], s, d) for d in SETUP], ignore_index=True) for s in SEEDS]


def links() -> pd.DataFrame:
    con = db.connect(hm.ROOT / "data" / "hi_medium.duckdb", read_only=True)
    return rings.laundering_links(con, hm.ROOT / "data" / "raw" / "hi_medium" / "HI-Medium_Patterns.txt", until=hm.PLAN.test[0])


def truth_of(lk: pd.DataFrame) -> pd.DataFrame:
    return opening.tag_truth(pd.concat([hm.read("truth", d) for d in SETUP], ignore_index=True), lk, hm.hub_ids())


def window(day: str) -> pd.DataFrame:
    return pd.concat([hm.read("edges", str(d.date()), ["src", "dst", "t", "row_id"]) for d in pd.date_range(end=day, periods=graph.WINDOW)], ignore_index=True)


def on(frame: pd.DataFrame, day: str) -> pd.DataFrame:
    return frame[frame["day"] == pd.Timestamp(day)].reset_index(drop=True)


# ------------------------------------------------------------------ A
def matched(day: str, who: str, missed: dict | None, seed: int):
    """(x, y, unit) of one day: positives of one group and their look-alikes. who: 'named' or 'unnamed'."""
    t, rows = hm.day_truth(day), hm.read("rows", day, ["node_id", *COLUMNS])
    pos = ((t["label"] == 1) & (t["listed"].astype(bool) == (who == "named"))).to_numpy()
    if missed is not None:
        pos = pos & t["node_id"].isin(missed[day]).to_numpy()
    m = ceiling.match(rows, pos, ((t["label"] == 0) & ~t["is_hub"]).to_numpy(), seed=seed)
    at = np.concatenate([np.flatnonzero(pos), m["row"].to_numpy()])
    y = np.repeat([1, 0], [int(pos.sum()), len(m)])
    unit = np.where(y == 1, t["ring"].to_numpy()[at], -1 - t["node_id"].to_numpy()[at])
    return rows[COLUMNS].to_numpy("float64")[at], y, unit


def small_model(x, y, seed: int):
    p = {"objective": "binary", "num_leaves": 15, "min_child_samples": 50, "learning_rate": 0.05, "bagging_fraction": 0.8, "bagging_freq": 1,
         "feature_fraction": 0.6, "seed": seed, "deterministic": True, "force_row_wise": True, "num_threads": 8, "verbose": -1}
    return lgb.train(p, lgb.Dataset(x, label=y, feature_name=COLUMNS), num_boost_round=200)


def run_ceiling() -> None:
    truth, tree = truth_of(links()), blend.average({"partner": frames("partner")})
    f = metrics.join_scores(truth, tree)
    f["group"], out, missed = ceiling.groups(f).to_numpy(), [], {}
    for d, one in f.groupby("day"):
        day, s, k = str(d.date()), one["score"].to_numpy(), folds.scaled_budget(len(one), PER_10K)
        chance = metrics._chance_on_list(s, k)
        y = one["label"].to_numpy()
        row = {"day": day, "positives": int(y.sum()), "alerts": k, "pr_auc": metrics.pr_auc(y, s),
               "pr_auc_if_named_rings_were_perfect": metrics.pr_auc(y, ceiling.perfect_on_named(s, y, one["listed"]))}
        for g in ceiling.NAMES:
            is_g = (one["group"] == g).to_numpy()
            row |= {f"share: {g}": is_g.sum() / y.sum(), f"found: {g}": chance[is_g].sum() / is_g.sum(),
                    f"share of misses: {g}": (1 - chance[is_g]).sum() / (y.sum() - chance[y == 1].sum())}
        out.append(row)
        missed[day] = set(one.loc[(one["group"] == ceiling.NAMES[2]).to_numpy() & (chance < 0.5), "node_id"])
    print(save(pd.DataFrame(out), "ceiling_groups").T.to_string())

    result, helps, usable = [], [], []
    for who in ("unnamed", "named"):
        data = [matched(d, who, None, seed=1) for d in LEARN]
        x, y = np.concatenate([a[0] for a in data]), np.concatenate([a[1] for a in data])
        check = {d: matched(d, who, missed if who == "unnamed" else None, seed=2) for d in SETUP}
        for name, target in ((who, y), *(((f"{who}, labels shuffled", np.random.default_rng(0).permutation(y)),) if who == "unnamed" else ())):
            models = [small_model(x, target, s) for s in SEEDS]
            for d, (cx, cy, unit) in check.items():
                p = np.mean([b.predict(cx, raw_score=True) for b in models], axis=0)
                low, high = ceiling.auc_range(cy, p, unit)
                result.append({"group": name, "day": d, "accounts": int(cy.sum()), "look_alikes": int((cy == 0).sum()), "roc_auc": ceiling.roc_auc(cy, p),
                               "low": low, "high": high, "verdict": ceiling.verdict(low, high)})
            if name != "unnamed":
                continue
            gain = pd.Series(np.mean([b.feature_importance("gain") for b in models], axis=0), index=COLUMNS)
            helps = (gain / gain.sum()).sort_values(ascending=False).head(12).rename("share_of_gain").rename_axis("column").reset_index()
            for d in SETUP:  # its own list of 50 per 10,000 on the whole day
                one = on(f, d)
                p = np.mean([b.predict(hm.read("rows", d, COLUMNS).to_numpy("float64"), raw_score=True) for b in models], axis=0)
                chance = metrics._chance_on_list(p, folds.scaled_budget(len(one), PER_10K))
                m = one["node_id"].isin(missed[d]).to_numpy()
                usable.append({"day": d, "missed_accounts": int(m.sum()), "found_by_the_special_model": chance[m].sum() / m.sum(),
                               "its_alerts_that_are_right": chance[one["label"] == 1].sum() / chance.sum(), "its_alerts_that_are_missed_accounts": chance[m].sum() / chance.sum()})
    for t, name in ((pd.DataFrame(result), "ceiling_matched"), (helps, "ceiling_columns"), (pd.DataFrame(usable), "ceiling_usable")):
        print(save(t, name).round(4).to_string(index=False), "\n")


# ------------------------------------------------------------------ B
def run_cases() -> None:
    lk, hubs = links(), hm.hub_ids()
    truth, out = truth_of(lk), []
    kinds = {"partner tree": frames("partner"), "GNN": frames("gnn")}
    kinds["average"] = [blend.average({"a": [a], "b": [b]}) for a, b in zip(kinds["partner tree"], kinds["GNN"])]
    for d in SETUP:
        e, t, today = window(d), on(truth, d), lk[lk["day"] == pd.Timestamp(d)]
        for name, seeds in kinds.items():
            for s, scores in enumerate(seeds):
                out.append({"model": name, "seed": s, "day": d} | cases.measure(on(scores, d), t, today, e, graph.day_index(d), folds.scaled_budget(len(t), PER_10K), hubs))
    t = save(pd.DataFrame(out), "cases")
    print(t.groupby(["model", "day"], sort=False).mean(numeric_only=True).drop(columns="seed").T.round(3).to_string())


# ------------------------------------------------------------------ C
def big_neighbours(e: pd.DataFrame, nodes) -> set[int]:
    """Partners of the 1% of accounts with the most transfers in the window."""
    e = e[e["src"] != e["dst"]]
    n = pd.concat([e["src"], e["dst"]]).value_counts()
    big = set(n[n.index.isin(nodes)].nlargest(max(1, len(nodes) // 100)).index)
    return set(e.loc[e["src"].isin(big), "dst"]) | set(e.loc[e["dst"].isin(big), "src"])


def run_blend() -> None:
    truth, hubs = truth_of(links()), hm.hub_ids()
    tree, gnn = frames("partner"), frames("gnn")
    edges = {d: window(d) for d in SETUP}
    look = lambda s: pd.concat([blend.second_look(on(s, d), edges[d], WEIGHT, hm.PLAN.learned_before, hubs) for d in SETUP], ignore_index=True)
    one = {"partner tree, 3 seeds averaged": blend.average({"t": tree}), "GNN, 3 seeds averaged": blend.average({"g": gnn}), "average": blend.average({"t": tree, "g": gnn})}
    one |= {"partner tree + second look": look(one["partner tree, 3 seeds averaged"]), "average + second look": look(one["average"])}
    ranges = save(pd.concat([opening.daily_range(truth, [s]).assign(model=n) for n, s in one.items()], ignore_index=True), "blend_ranges")
    print(ranges.pivot(index="model", columns="day", values="pr_auc").reindex(one).round(4).to_string())
    pairs = [("average", "GNN, 3 seeds averaged"), ("average", "partner tree, 3 seeds averaged"), ("average + second look", "average"),
             ("partner tree + second look", "partner tree, 3 seeds averaged")]
    diffs = [compare.daily_difference(truth, [one[a]], [one[b]]).assign(pair=f"{a} minus {b}") for a, b in pairs]
    two = [blend.average({"t": [a], "g": [b]}) for a, b in zip(tree, gnn)]  # only 2 trained models against 3
    diffs.append(compare.daily_difference(truth, two, [one["GNN, 3 seeds averaged"]]).assign(pair="one tree + one GNN minus GNN, 3 seeds averaged"))
    print(save(pd.concat(diffs, ignore_index=True), "blend_differences").round(4).to_string(index=False))
    for a, d in zip([p[0] for p in pairs], diffs):
        print(a, "clearly beats", d["pair"].iloc[0].split(" minus ")[1], ":", opening.clearly_beats(d))
    out = []
    for d in SETUP:
        t = on(truth, d)
        near, label = big_neighbours(edges[d], t["node_id"]), t.set_index("node_id")["label"]
        for n, s in one.items():
            alerts = cases.alert_list(on(s, d)[["node_id", "score"]], folds.scaled_budget(len(t), PER_10K))
            wrong = alerts[label.reindex(alerts).to_numpy() == 0]
            out.append({"model": n, "day": d, "alerts": len(alerts), "wrong": len(wrong), "wrong_next_to_a_big_account": int(np.isin(wrong, list(near)).sum())})
    print(save(pd.DataFrame(out), "blend_big_accounts").to_string(index=False))


if __name__ == "__main__":
    todo = {"ceiling": run_ceiling, "cases": run_cases, "blend": run_blend}
    if len(sys.argv) != 2 or sys.argv[1] not in todo:
        sys.exit(__doc__)
    trees.check_columns(COLUMNS)
    todo[sys.argv[1]]()
