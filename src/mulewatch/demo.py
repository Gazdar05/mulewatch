"""Saved results for the demo site: alerts, scores, reasons and money flow of the first accounts of Sep 7 and 8.

Everything comes from a service.Store, so the demo shows what the service answers. Accounts and partners get made-up
names (A01, P1): no node id, account id, bank or time leaves this file. No label is read.
exact=True   real totals, for a screen on this computer
exact=False  totals in wide bands, the only form that may ever be public, and only if linkage() says it is safe
"""

from __future__ import annotations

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
