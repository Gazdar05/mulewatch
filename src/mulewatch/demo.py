"""Saved results for the demo site: alerts, scores, reasons and money flow of the first accounts of Sep 7 and 8.

Everything comes from a service.Store, so the demo shows what the service answers. Accounts and partners get made-up
names (A01, P1): no node id, account id, bank or time leaves this file. No label is read.
exact=True   real totals, for a screen on this computer
exact=False  totals in wide bands, the only form that may ever be public, and only if linkage() says it is safe
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from mulewatch import graph, score_store as ss, service as sv

DAYS = ss.VALIDATION_DAYS
NOTE = ("Release 1 models on Sep 7-8, 2022, two days that were used to choose them. Development days, not a test. " + sv.BENCHMARK)
COUNT_STEPS, USD_STEPS = (1, 2, 5, 10, 20, 50, 100, 1_000), (0, 100, 1_000, 10_000, 100_000, 1_000_000, 10_000_000)
SHOWN_PARTNERS, ALIKE = 8, 10  # a public case must look like at least this many accounts of its day


def band(x: float, steps) -> str:
    """The band x lies in: "0", "2-4", "1,000+" ... Bands are half open, so every number has exactly one."""
    if x == 0:
        return "0"
    i = int(np.searchsorted(steps, x, side="right"))
    if i == 0:
        return f"under {steps[0]:,}"
    if i == len(steps):
        return f"{steps[-1]:,}+"
    low, high = steps[i - 1], steps[i]
    if steps is COUNT_STEPS:
        return f"{low:,}" if high - low == 1 else f"{low:,}-{high - 1:,}"
    return f"{low:,}-{high:,}"


def flows(edges: pd.DataFrame, node_id: int, day: pd.Timestamp) -> dict:
    """Totals per partner in the 3 days up to `day`: {"sent": frame, "received": frame} with partner, transfers, usd, formats."""
    win, out = graph.window_edges(edges, day), {}
    for side, mine, other in (("sent", "src", "dst"), ("received", "dst", "src")):
        e = win[(win[mine] == node_id) & (win[other] != node_id)]
        g = e.assign(payment_format=e["payment_format"].astype(str)).groupby(other)
        t = pd.DataFrame({"transfers": g.size(), "usd": g["usd"].sum(), "formats": g["payment_format"].agg(lambda s: sorted(set(s)))})
        out[side] = t.rename_axis("partner").reset_index().sort_values(["usd", "partner"], ascending=[False, True], ignore_index=True)
    return out


def case(store: sv.Store, node_id: int, day: pd.Timestamp, name: str, exact: bool) -> dict:
    s, e, f = store.score(node_id, day), store.explain(node_id, day, 5), flows(store.edges, node_id, day)
    count = (lambda x: int(x)) if exact else (lambda x: band(x, COUNT_STEPS))
    usd = (lambda x: round(float(x), 2)) if exact else (lambda x: band(x, USD_STEPS))
    names = {}  # the same partner keeps its name on both sides
    sides = {}
    for side in ("received", "sent"):
        t, ev = f[side], e["evidence"][side]
        if len(t) != ev["partners"] or int(t["transfers"].sum()) != ev["transfers"] or abs(t["usd"].sum() - ev["usd_total"]) > 0.01:
            raise ValueError("the partner totals do not add up to the service's totals")
        shown = [{"name": names.setdefault(int(r.partner), f"P{len(names) + 1}"), "transfers": count(r.transfers), "usd": usd(r.usd),
                  "formats": r.formats} for r in t.head(SHOWN_PARTNERS).itertuples()]
        rest = t.iloc[SHOWN_PARTNERS:]
        sides[side] = {"transfers": count(ev["transfers"]), "partners": count(ev["partners"]), "usd": usd(ev["usd_total"]),
                       "formats": sorted(k for k, n in ev["by_format"].items() if n), "shown": shown,
                       "others": {"partners": count(len(rest)), "transfers": count(rest["transfers"].sum()), "usd": usd(rest["usd"].sum())}}
    reasons = [{"feature": r["feature"], "raises": r["contribution"] > 0, "contribution": round(r["contribution"], 3)}
               | ({"value": r["value"]} if exact else {}) for r in e["reasons"]]
    return {"name": name, "gnn_place": s["rank_gnn"], "gnn_score": round(s["score_gnn"], 3 if exact else 1), "tree_place": s["rank_tree_v2"],
            "tree_score": round(s["score_tree_v2"], 3 if exact else 1), "window": e["evidence"]["window"], "flow": sides, "reasons": reasons}


def export(store: sv.Store, k: int, exact: bool) -> dict:
    out = {"note": NOTE, "exact": exact, "rank_model": "GNN (release 1)", "reason_model": "tree v2 (release 1)", "days": []}
    for d in DAYS:
        day = pd.Timestamp(d)
        found = store.alerts(day, k)["alerts"]
        active = int((store.scores["day"] == day).sum())
        cases = [case(store, a["node_id"], day, f"{'A' if d == DAYS[0] else 'B'}{i:02d}", exact) for i, a in enumerate(found, 1)]
        out["days"].append({"day": d, "active_accounts": active, "cases": cases})
    return out


def linkage(edges: pd.DataFrame, nodes, day: pd.Timestamp) -> pd.DataFrame:
    """How many accounts of the window look exactly like each of `nodes` in the PUBLIC (banded) form?
    Someone with the public dataset can compute the same bands for every account, so 1 means the made-up name gives nothing.
    totals: the banded totals of both sides. flow: also the banded partners shown in the picture."""
    win = graph.window_edges(edges, day)
    win = win.loc[win["src"] != win["dst"], ["src", "dst", "usd"]]
    count = lambda x: np.searchsorted(COUNT_STEPS, x, side="right")  # the number of the band, as in band()
    usd = lambda x: np.where(x == 0, 0, np.searchsorted(USD_STEPS, x, side="right") + 1)
    mark = np.random.default_rng(0).integers(1, 2**63, (len(COUNT_STEPS) + 1, len(USD_STEPS) + 2), dtype=np.uint64)
    parts = []
    for mine, other in (("src", "dst"), ("dst", "src")):
        pair = win.groupby([mine, other], sort=False)["usd"].agg(["size", "sum"]).reset_index()
        # the banded partners as one number: the sum of one random mark per partner is the same for the same set of bands
        pair["mark"] = mark[count(pair["size"].to_numpy()), usd(pair["sum"].to_numpy())]
        g = pair.groupby(mine, sort=False)
        n, p, total = g["size"].sum(), g.size(), g["sum"].sum()
        parts.append(pd.DataFrame({"n": count(n.to_numpy()), "p": count(p.to_numpy()), "usd": usd(total.to_numpy()), "mark": g["mark"].sum().to_numpy()},
                                  index=n.index))
    t = pd.merge(*(x.astype("UInt64") for x in parts), left_index=True, right_index=True, how="outer", suffixes=("_sent", "_received")).fillna(0)
    totals = [c for c in t if not c.startswith("mark")]
    return pd.DataFrame({"alike_totals": t.groupby(totals)["n_sent"].transform("size"),
                         "alike_flow": t.groupby(list(t))["n_sent"].transform("size")}).reindex(nodes)


# ------------------------------------------------------------------ the model comparison, from the saved result files
RESULT_FILES = ("compare_test.csv", "hi_medium_setup_runs.csv", "investigator_rescored_summary.csv", "hi_medium_single_columns.csv", "hi_medium_shuffled.csv",
                "hi_medium_shuffled_gnn.csv", "hi_medium_setup_ranges.csv", "hi_medium_test_ranges.csv")
SINGLE_COLUMN_LINE, SHUFFLED_LINE = 0.10, 2.0  # docs/hi_medium_recipe.md: the second one is times guessing
SHUFFLED_TREE_ROUNDS = 150  # hi_medium_trees.py shuffled used the shortest length; its file does not say so


def results(root: Path) -> dict:
    """Totals only, so this file may be public. What has no saved file is "pending". Nothing is computed from scores."""
    folder = Path(root) / "docs" / "results"
    read = lambda name: pd.read_csv(folder / name) if (folder / name).exists() else None

    t = read("compare_test.csv")
    release_1 = []
    for m in ("GNN", "tree v2", "tree v1"):
        rows = t[t["model"] == m].set_index("view")
        a = rows.loc["all"]
        release_1.append({"model": m, "pr_auc": a["pr_auc"], "low": a["pr_auc_low"], "high": a["pr_auc_high"], "guessing": a["base_rate"],
                          "precision_100": a["precision_100"], "recall_100": a["recall_100"], "f1": a["f1"],
                          "pr_auc_by_day": {d: float(rows.loc[d, "pr_auc"]) for d in ("2022-09-09", "2022-09-10")}})
    q = read("investigator_rescored_summary.csv").set_index("run").loc["held-out"]

    def ranges(name: str, note: str):
        r = read(name)
        if r is None:
            return "pending"
        out = []
        for m in ("tree", "partner", "gnn"):
            rows = r[r["recipe"] == m].set_index("day")
            a = rows.loc["all days"]
            out.append({"model": m, "pr_auc": float(a["pr_auc"]), "low": float(a["low"]), "high": float(a["high"]),
                        "pr_auc_by_day": {d: float(v) for d, v in rows["pr_auc"].items() if d != "all days"}})
        return {"note": note, "models": out}

    single = read("hi_medium_single_columns.csv")["best"].max()
    checks = [{"check": "highest single column", "value": float(single), "line": SINGLE_COLUMN_LINE,
               "outcome": "passed" if single <= SINGLE_COLUMN_LINE else "FAILED"}]
    runs = read("hi_medium_setup_runs.csv")
    for who, recipe, name in (("trees", "partner", "hi_medium_shuffled.csv"), ("GNN", "gnn", "hi_medium_shuffled_gnn.csv")):
        s = read(name)
        if s is not None:  # the recipe's two conditions: the average is under the line, and every real run beats every shuffled one
            line = SHUFFLED_LINE * float(s["base_rate"].iloc[0])
            real = runs[(runs["recipe"] == recipe) & runs["day"].isin(s["day"]) & runs["length"].isin(s.get("length", [SHUFFLED_TREE_ROUNDS]))]["pr_auc"].min()
        checks.append({"check": f"shuffled labels, {who}", "outcome": "pending"} if s is None else
                      {"check": f"shuffled labels, {who}", "value": float(s["pr_auc"].mean()), "line": line, "runs": len(s),
                       "highest": float(s["pr_auc"].max()), "lowest_real": float(real),
                       "outcome": "passed" if s["pr_auc"].mean() < line and real > s["pr_auc"].max() else "FAILED"})
    return {"benchmark": "Evaluated on a public synthetic benchmark (IBM AMLworld). It says nothing about real banks.",
            "release_1_test": {"note": "HI-Small, Sep 9-10, opened once. An audit later found a setup fault in both trees, so the GNN's lead does "
                                       "not show that a graph network is needed.",
                               "models": release_1, "investigator_v1": {"right": int(q["corrected_passed"]), "of": int(q["questions"])}},
            "release_2_setup": ranges("hi_medium_setup_ranges.csv", "HI-Medium, Sep 9-11: set-up days that chose the training length and the "
                                                                    "cut-offs. This is not a final result."),
            "release_2_test": ranges("hi_medium_test_ranges.csv", "HI-Medium, Sep 12-16, opened once."), "leak_checks": checks}


# ------------------------------------------------------------------ the data file for a public demo: real totals, invented accounts
SITE_FILES = ("hi_medium_test_runs.csv", "hi_medium_test_differences.csv", "hi_medium_test_headline.json", "investigator_v2_heldout_summary.csv")
RESULT_FILES = (*RESULT_FILES, *SITE_FILES)
EXPLAINED = {"ach_share": "share of its transfers paid by ACH", "max_usd_ach": "its largest ACH payment", "in_partners": "accounts that paid it",
             "out_partners": "accounts it paid", "new_partner_share": "share of partners it never dealt with before", "best_match_3d": "how closely money out matches money in",
             "median_gap_minutes": "usual minutes between two transfers", "payer_max_ach_share": "highest ACH share among the accounts that paid it"}
_MADE_UP = [  # name, story, places (partner tree, GNN), received, sent as (partner, transfers, US dollars, payment type), reasons (feature, value, push)
    ("Example 1", "Many small payments come in, one large payment goes out the next day.", (12, 9),
     [(f"P{i}", 1, usd, "ACH") for i, usd in enumerate((2100, 1850, 2400, 1990, 2250, 1760), 1)], [("P7", 1, 12100, "ACH")],
     [("in_partners", 6, 1.4), ("new_partner_share", 1.0, 1.2), ("best_match_3d", 0.98, 0.8), ("ach_share", 1.0, 0.7)]),
    ("Example 2", "One payment comes in and nearly the same amount leaves within hours.", (31, 44),
     [("P1", 1, 8400, "ACH")], [("P2", 1, 8350, "ACH")],
     [("best_match_3d", 0.99, 1.3), ("max_usd_ach", 8400, 1.0), ("median_gap_minutes", 190, 0.6), ("ach_share", 1.0, 0.5)]),
    ("Example 3", "One payment comes in and is split over five accounts.", (57, 23),
     [("P1", 1, 15000, "ACH")], [(f"P{i}", 1, usd, "ACH") for i, usd in enumerate((3100, 2900, 2950, 3050, 2800), 2)],
     [("out_partners", 5, 1.1), ("payer_max_ach_share", 1.0, 0.9), ("max_usd_ach", 15000, 0.8), ("new_partner_share", 0.8, 0.5)]),
    ("Example 4", "A shop with regular customers. The model raises it, a person would probably close it: a false alarm.", (402, 1310),
     [("P1", 4, 320, "Credit Card"), ("P2", 3, 210, "Credit Card"), ("P3", 2, 145, "Cheque")], [("P4", 1, 500, "ACH")],
     [("in_partners", 3, 0.4), ("max_usd_ach", 500, 0.2), ("best_match_3d", 0.74, 0.1), ("new_partner_share", 0.0, -0.9)]),
]


def made_up_cases() -> list[dict]:
    """Written by hand above. No data file is read, so no real account can be in here."""
    out = []
    for name, story, (tree, gnn), received, sent, reasons in _MADE_UP:
        side = lambda rows: {"transfers": sum(r[1] for r in rows), "partners": len(rows), "usd": sum(r[2] for r in rows), "formats": sorted({r[3] for r in rows}),
                             "shown": [{"name": n, "transfers": t, "usd": u, "formats": [f]} for n, t, u, f in rows]}
        out.append({"name": name, "made_up": True, "story": story, "tree_place": tree, "gnn_place": gnn, "flow": {"received": side(received), "sent": side(sent)},
                    "reasons": [{"feature": f, "in_words": EXPLAINED[f], "value": v, "raises": push > 0, "contribution": push} for f, v, push in reasons]})
    return out


def site(root: Path) -> dict:
    """Everything a public demo may show. Real numbers are totals from docs/results; every account is invented."""
    folder, out = Path(root) / "docs" / "results", results(root)
    runs, diffs = pd.read_csv(folder / SITE_FILES[0]), pd.read_csv(folder / SITE_FILES[1])
    head, asked = json.loads((folder / SITE_FILES[2]).read_text(encoding="utf-8")), pd.read_csv(folder / SITE_FILES[3])
    mean, part = runs.groupby("recipe").mean(numeric_only=True), "recall_50_per_10k_"
    new = runs["positives_listed"] - runs["positives_under_way"]
    runs["new_found"] = (runs[part + "listed"] * runs["positives_listed"] - runs[part + "under_way"] * runs["positives_under_way"]) / new
    for m in out["release_2_test"]["models"]:
        r = mean.loc[m["model"]]
        m |= {"f1": float(r["f1"]), "budgets": {title: {"precision": float(r[f"precision_{k}"]), "recall": float(r[f"recall_{k}"])} for k, title in
                                                 (("100", "100 alerts a day"), ("5_per_10k", "5 per 10,000 accounts"), ("50_per_10k", "50 per 10,000 accounts"))},
              "found_at_50_per_10k": {"ring already running": float(r[part + "under_way"]), "ring new that day": float(runs.loc[runs["recipe"] == m["model"], "new_found"].mean()),
                                      "no named pattern": float(r[part + "unlisted"])}}
    out["release_2_test"]["differences"] = diffs[diffs["day"] == "all days"].drop(columns="day").to_dict("records")
    out["headline"] = {"model": head["headline"], "wording": head["wording"]}
    own = asked[asked["router"] == "keywords"].set_index("group")
    out["investigator_v2"] = {k: {"right": int(own.loc[g, "right"]), "of": int(own.loc[g, "of"])} for k, g in (("outside_questions", "20 from outside"), ("own_questions", "60 by Claude"))}
    return {"benchmark": out.pop("benchmark"), "real_totals": out,
            "made_up_examples": {"note": "These accounts are invented to show how the tool works. They are not in the dataset and no model scored them.", "cases": made_up_cases()}}
