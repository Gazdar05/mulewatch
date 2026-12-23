"""Release 3 ideas 1 and 2 (docs/blend_definition.md). Nothing here learns from data, so there is nothing to overfit
except the choice to use it.

Idea 1, average: the tree's seeds are averaged, the GNN's seeds are averaged, then the two averages are averaged. Scores
are the models' raw log-odds.
Idea 2, second look: an account is raised when a partner of the last 3 days scores high too. A partner's score is not a
label, but it comes from a model that learned from labels. Zayyan allowed it on 2026-12-24 on one condition: the first
model never trained on the day being scored. The code refuses anything else.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mulewatch import cases, graph

KEY = ["node_id", "day"]


def average(models: dict[str, list[pd.DataFrame]]) -> pd.DataFrame:
    """{kind of model: one score table per seed} -> one table. Every kind counts the same, however many seeds it has."""
    first = next(iter(models.values()))[0].sort_values(KEY).reset_index(drop=True)
    total = np.zeros(len(first))
    for frames in models.values():
        kind = np.zeros(len(first))
        for f in frames:
            f = f.sort_values(KEY).reset_index(drop=True)
            if not f[KEY].equals(first[KEY]):
                raise ValueError("the models did not score the same accounts")
            kind += f["score"].to_numpy(dtype=float)
        total += kind / len(frames)
    return first[KEY].assign(score=total / len(models))


def second_look(scores: pd.DataFrame, edges: pd.DataFrame, weight: float, learned_before, hubs=(), window: int = graph.WINDOW) -> pd.DataFrame:
    """One day. New score = own score + weight x how far the highest-scored partner lies above the middle score of the day
    (never below 0). A hub gives nothing to its partners. Partners that were not active on the day have no score."""
    cases._no_labels(scores)
    cases._no_labels(edges)
    day = pd.Timestamp(scores["day"].iloc[0])
    if scores["day"].nunique() != 1:
        raise ValueError("one day at a time")
    if day < pd.Timestamp(learned_before):
        raise ValueError(f"the first model learned from days before {learned_before}, so it may have learned from {day.date()}")
    k = graph.day_index(day)
    t = edges["t"].to_numpy()
    now = (t >= (k - window + 1) * graph.DAY_MINUTES) & (t < (k + 1) * graph.DAY_MINUTES)
    at = pd.Index(scores["node_id"])
    a, b = at.get_indexer(edges["src"].to_numpy()[now]), at.get_indexer(edges["dst"].to_numpy()[now])
    ok = (a >= 0) & (b >= 0) & (a != b)
    a, b = a[ok], b[ok]
    own = scores["score"].to_numpy(dtype=float)
    lift = np.maximum(own - np.median(own), 0.0)
    if len(hubs):
        lift[at.isin(list(hubs))] = 0.0
    best = np.zeros(len(own))
    np.maximum.at(best, a, lift[b])
    np.maximum.at(best, b, lift[a])
    return scores[KEY].assign(score=own + weight * best)
