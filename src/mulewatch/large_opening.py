"""The report of the HI-Large final test: three weeks, one day in memory at a time (docs/hi_large_recipe.md).

Nothing here chooses anything on a test day. The ranges come from large_dev.ranges, the rule "clearly beats" is the one
release 2 used (opening.clearly_beats): the range is above 0 and at least 80% of the days are won, here 17 of 21.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mulewatch import folds, metrics, opening


def headline(order: list[str], differences: dict[tuple[str, str], pd.DataFrame]) -> dict:
    """Start with the first recipe. Each next one takes its place only if it clearly beats it.
    differences: {(next, in place): day, difference, low, high, with a last row "all days"}."""
    top, steps = order[0], []
    for name in order[1:]:
        d = differences[name, top]
        won = opening.clearly_beats(d)
        below = d.set_index("day").loc["all days", "high"] < 0
        steps.append({"recipe": name, "against": top, "wording": "clearly beats" if won else "clearly lower" if below else "no clear difference"})
        top = name if won else top
    return {"headline": top, "steps": steps}


def day_row(truth: pd.DataFrame, scores: pd.DataFrame, cutoff: float) -> dict:
    """One list on one day. Three groups: a named ring already running, a named ring new that day, no named pattern."""
    f = metrics.join_scores(truth, scores)
    m = folds.measure(truth, scores, draws=0)
    y, s = f["label"].to_numpy(), f["score"].to_numpy(dtype=float)
    m |= {"f1": metrics.f1_at(y, s, cutoff), "f1_cutoff": cutoff, "flagged_at_cutoff": int((s >= cutoff).sum())}
    positive, listed, running = (y == 1), f["listed"].to_numpy(dtype=bool), f["under_way"].to_numpy(dtype=bool)
    groups = {"running": positive & running, "named_new": positive & listed & ~running, "no_pattern": positive & ~listed & ~running}
    for name, k in (("100", folds.FIXED_BUDGET), *((f"{p}_per_10k", folds.scaled_budget(len(f), p)) for p in folds.PER_10K)):
        chance = metrics._chance_on_list(s, k)
        for g, rows in groups.items():
            m[f"positives_{g}"] = int(rows.sum())
            m[f"recall_{name}_{g}"] = float(chance[rows].sum() / rows.sum()) if rows.any() else float("nan")
    return m


def f1_cutoff(days: list[tuple[np.ndarray, np.ndarray]]) -> tuple[float, float]:
    """(best F1, cut-off) on several development days together. days: (labels, scores) of each."""
    return metrics.best_f1(np.concatenate([d[0] for d in days]), np.concatenate([d[1] for d in days]))
