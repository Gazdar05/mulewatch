"""Which positives belong together (release 2). For error ranges only, never a model input.

Laundering comes in rings: if one member is easy to find, the others often are too. Re-drawing single
accounts treats them as separate evidence and makes the range too narrow, so ranges re-draw rings.
A ring joins every account linked by laundering transfers of the scored days: accounts of the same listed
attempt, and the two ends of an unlisted laundering transfer. Hubs never link accounts (one hub would tie
hundreds of strangers together). Every other account is a ring of its own.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mulewatch import db, patterns


def laundering_links(con, patterns_path, until) -> pd.DataFrame:
    """day, from_node, to_node, attempt_id (-1 if unlisted), started (first day of the attempt), for the
    laundering transfers BEFORE `until`. Later rows are dropped before anything is matched."""
    rows = db.run(con, "labels_laundering_rows")
    rows = rows[rows["ts"] < pd.Timestamp(until)].reset_index(drop=True)
    listed = patterns.to_frame(patterns.parse_blocks(patterns_path))
    tagged = patterns.tag_laundering(rows.drop(columns="row_id"), listed)
    tagged["row_id"] = rows["row_id"].to_numpy()  # tag_laundering keeps the left row order
    con.register("wanted_rows", tagged[["row_id"]])
    try:
        ends = con.execute("SELECT row_id, from_node, to_node FROM transaction_labels JOIN wanted_rows USING (row_id)").df()
    finally:
        con.unregister("wanted_rows")
    out = tagged[["row_id", "ts", "attempt_id"]].merge(ends, on="row_id", validate="one_to_one")
    out["day"] = out["ts"].dt.normalize()
    out["attempt_id"] = out["attempt_id"].fillna(-1).astype("int64")
    out["started"] = out.groupby("attempt_id")["day"].transform("min").where(out["attempt_id"] >= 0)
    return out[["day", "from_node", "to_node", "attempt_id", "started"]]


def ring_ids(nodes, links: pd.DataFrame, hubs=()) -> pd.Series:
    """{node_id: ring} for `nodes`. links: from_node, to_node, attempt_id of the scored days."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    hubs = set(hubs)
    ids = pd.Index(np.unique(np.concatenate([np.asarray(nodes), links["from_node"], links["to_node"]])).astype("int64"))
    n = len(ids)
    attempts = links["attempt_id"].to_numpy().copy()
    unlisted = attempts < 0
    attempts[unlisted] = -1 - np.arange(unlisted.sum())  # each unlisted transfer links its own two ends
    code, groups = pd.factorize(attempts)
    left = np.concatenate([links["from_node"].to_numpy(), links["to_node"].to_numpy()])
    right = np.concatenate([code, code]) + n
    keep = ~np.isin(left, list(hubs)) if hubs else np.ones(len(left), dtype=bool)
    left, right = ids.get_indexer(left[keep]), right[keep]
    size = n + len(groups)
    _, ring = connected_components(coo_matrix((np.ones(len(left)), (left, right)), shape=(size, size)), directed=False)
    return pd.Series(ring[:n], index=ids).loc[np.asarray(nodes)]
