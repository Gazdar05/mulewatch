"""Choosing the training length and the F1 cut-off on the set-up days (docs/hi_medium_recipe.md). Nothing else is chosen."""

from __future__ import annotations

import pandas as pd

from mulewatch import metrics

NOISE = 0.005  # lengths this close to the best count as equal, and then the shortest is taken


def choose_length(runs: pd.DataFrame) -> int:
    """runs: length, seed, day, pr_auc. Highest mean over days and seeds; every length needs the same days and seeds."""
    if runs.duplicated(["length", "seed", "day"]).any():
        raise ValueError("a run is listed twice")
    table = runs.pivot(index=["seed", "day"], columns="length", values="pr_auc")
    if table.isna().any().any():
        raise ValueError("every length needs every seed and day")
    mean = table.mean()
    return int(min(n for n in mean.index if mean[n] >= mean.max() - NOISE))


def f1_cutoff(truth: pd.DataFrame, scores: pd.DataFrame) -> tuple[float, float]:
    """(best F1, cut-off) on all set-up days together; frozen afterwards."""
    f = metrics.join_scores(truth, scores)
    return metrics.best_f1(f["label"], f["score"])
