"""Release 2, step 5: what an account's partners look like. The 66 columns are listed in docs/partner_columns.md.

A tree sees one account at a time. These columns tell it, for the accounts that paid this account (payer)
and the accounts it paid (payee), what those partners did up to the end of the same day. It is the same
information one step of a graph network passes along, written as plain averages and maxima.
"""

from __future__ import annotations

import pandas as pd

from mulewatch import db, graph

# The partner's own columns that are summarised, by group. All are approved columns of features.FEATURES.
OWN = {"activity": ("out_count", "in_count", "out_partners", "in_partners", "in_partners_3d"),
       "ach": ("ach_share", "ach_out", "ach_in", "max_usd_ach", "prev_ach_count"),
       "money": ("usd_out", "usd_in"),
       "habits": ("new_partner_share", "best_match_3d")}
LINK = ("link_count", "link_active_share", "link_transfers", "link_max_usd_ach", "link_ach_share")
SIDES = ("payer", "payee")
GROUPS = {"link": tuple(f"{s}_{c}" for s in SIDES for c in LINK)} | {
    g: tuple(f"{s}_{how}_{c}" for s in SIDES for c in own for how in ("mean", "max")) for g, own in OWN.items()}
COLUMNS = tuple(c for g in GROUPS.values() for c in g)  # the 66 columns
OWN_COLUMNS = tuple(c for own in OWN.values() for c in own)


def build(con, window_edges: pd.DataFrame, day_rows: pd.DataFrame, day) -> pd.DataFrame:
    """node_id and the 66 columns for every account with a partner in the 3 days up to `day`.

    window_edges: graph.EDGE_COLUMNS of D-2 .. D. day_rows: node_id, day and the approved columns of day D."""
    day = pd.Timestamp(day)
    k = graph.day_index(day)
    first, end = (k - graph.WINDOW + 1) * graph.DAY_MINUTES, (k + 1) * graph.DAY_MINUTES
    if len(window_edges) and (window_edges["t"].min() < first or window_edges["t"].max() >= end):
        raise ValueError(f"a transfer lies outside the 3 days up to {day.date()}")
    if (pd.to_datetime(day_rows["day"]) != day).any():
        raise ValueError(f"partner rows must be of {day.date()} only")
    con.register("window_edges", window_edges[["src", "dst", "t", "usd", "payment_format"]])
    con.register("day_rows", day_rows[["node_id", *OWN_COLUMNS]])
    try:
        out = db.run(con, "partner_columns")
    finally:
        con.unregister("window_edges")
        con.unregister("day_rows")
    if set(out.columns) != {"node_id", *COLUMNS}:
        raise ValueError(f"unexpected columns {sorted(set(out.columns) ^ {'node_id', *COLUMNS})}")
    out[list(COLUMNS)] = out[list(COLUMNS)].astype("float64")
    return out[["node_id", *COLUMNS]]
