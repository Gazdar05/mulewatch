"""Release 3, step B: the alerts of one day, grouped into cases an investigator can open. Rules: docs/cases_definition.md.

A case is a set of alerts tied together by transfers: two alerts join when one paid the other within the 3 days up to
the end of the scored day. Hubs never link accounts and always stay alone. Grouping uses scores and transfers only: a
table with a label column is refused, so nobody can pass one by accident. Labels come in only in measure().
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mulewatch import graph


def _no_labels(frame: pd.DataFrame) -> None:
    bad = [c for c in frame.columns if c in ("label", "is_laundering", "typology", "attempt_id", "ring", "listed", "under_way")]
    if bad:
        raise ValueError(f"cases are made without labels, got {bad}")


def alert_list(scores: pd.DataFrame, k: int) -> np.ndarray:
    """The k accounts with the highest scores. Equal scores: the lower node_id first, which means nothing but is fixed."""
    _no_labels(scores)
    return scores.sort_values(["score", "node_id"], ascending=[False, True])["node_id"].to_numpy()[:k]


def group(alerts, edges: pd.DataFrame, day_index: int, hubs=(), window: int = graph.WINDOW) -> pd.Series:
    """{node_id: case number}, in the order of `alerts`, cases numbered by their first alert. edges: src, dst, t."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    _no_labels(edges)
    alerts = np.asarray(alerts, dtype="int64")
    if not len(alerts):
        return pd.Series([], index=pd.Index([], dtype="int64"), dtype="int64")
    may_link = pd.Index(alerts[~np.isin(alerts, list(hubs))]) if len(hubs) else pd.Index(alerts)
    t = edges["t"].to_numpy()
    e = edges[(t >= (day_index - window + 1) * graph.DAY_MINUTES) & (t < (day_index + 1) * graph.DAY_MINUTES)]
    e = e[e["src"].isin(may_link) & e["dst"].isin(may_link)]
    at = pd.Index(alerts)
    n = len(alerts)
    _, code = connected_components(coo_matrix((np.ones(len(e)), (at.get_indexer(e["src"]), at.get_indexer(e["dst"]))), shape=(n, n)), directed=False)
    return pd.Series(pd.factorize(code)[0].astype("int64"), index=at)


def _share(part, whole) -> float:
    return float(part / whole) if whole else float("nan")


def measure(scores: pd.DataFrame, truth: pd.DataFrame, links: pd.DataFrame, edges: pd.DataFrame, day_index: int, k: int, hubs=()) -> dict:
    """One day. truth: node_id, label. links: that day's rings.laundering_links (from_node, to_node, attempt_id).

    Leaving out the lone alerts is compared with leaving out the same number of LOWEST scores: a lone alert often has a low
    score too, so grouping is only worth something if it beats that simpler rule."""
    alerts = alert_list(scores[["node_id", "score"]], k)
    case = group(alerts, edges[["src", "dst", "t"]], day_index, hubs)
    size = case.map(case.value_counts())
    right = pd.Series(truth.set_index("node_id")["label"].reindex(alerts).to_numpy(), index=case.index).astype(float)
    alone = size == 1
    n_lone, kept_by_score = int(alone.sum()), right.iloc[: len(alerts) - int(alone.sum())]
    named = links[links["attempt_id"] >= 0]
    members = pd.concat([named[["attempt_id", c]].set_axis(["attempt_id", "node_id"], axis=1) for c in ("from_node", "to_node")]).drop_duplicates()
    found = lambda nodes: int(members.loc[members["node_id"].isin(nodes), "attempt_id"].nunique())
    n_cases = int(case.nunique())
    n_grouped = n_cases - n_lone
    rings, rings_grouped = found(alerts), found(alerts[~alone.to_numpy()])
    per_case = right.groupby(case).max()
    return {"alerts": len(alerts), "cases": n_cases, "lone": n_lone, "largest": int(size.max()) if len(size) else 0,
            "precision": float(right.mean()), "precision_grouped": _share(right[~alone].sum(), (~alone).sum()), "precision_lone": _share(right[alone].sum(), n_lone),
            "cases_with_a_right_alert": float(per_case.mean()), "grouped_cases_with_a_right_alert": float(per_case[size.groupby(case).first() > 1].mean()),
            "rings_active": int(members["attempt_id"].nunique()), "rings_found": rings, "rings_found_grouped": rings_grouped,
            "rings_per_100_cases": 100 * _share(rings, n_cases), "rings_per_100_grouped_cases": 100 * _share(rings_grouped, n_grouped),
            "work_saved_without_lone": _share(n_lone, len(alerts)), "right_kept_without_lone": _share(right[~alone].sum(), right.sum()),
            "right_kept_without_lowest": _share(kept_by_score.sum(), right.sum())}
