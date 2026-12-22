"""Day 18 preparation: put the GNN and both trees side by side on the same rows. Rules: docs/day18_checklist.md.

Every model is measured by metrics.evaluate with its own FROZEN cut-off, so nothing is chosen on the
scored days. The difference between two models uses the same 200 random re-draws of the accounts for
both (a paired comparison): luck in which accounts were drawn hits both models alike and cancels out.
Nothing here opens a locked part by itself; opened_once() only makes sure that one approved opening
leaves one line in the log, however many tables are then read from it.
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pandas as pd

from mulewatch import metrics, splits


def evaluate_all(truth: pd.DataFrame, scores: dict, cutoffs: dict, part: str, known, draws: int = metrics.DRAWS) -> pd.DataFrame:
    """metrics.evaluate for every scorer, with its frozen cut-off. One row per model and view."""
    if set(scores) != set(cutoffs):
        raise ValueError(f"every model needs its frozen cut-off: {sorted(set(scores) ^ set(cutoffs))}")
    bad = [m for m, c in cutoffs.items() if c is None or not np.isfinite(c)]
    if bad:
        raise ValueError(f"no frozen cut-off for {bad}: it is chosen on validation, never here")
    parts = [metrics.evaluate(truth, s, part=part, cutoff=cutoffs[m], known=known, draws=draws).assign(model=m)
             for m, s in scores.items()]
    out = pd.concat(parts, ignore_index=True)
    return out[["model"] + [c for c in out.columns if c != "model"]]


def paired_difference(truth: pd.DataFrame, a: pd.DataFrame, b: pd.DataFrame, draws: int = metrics.DRAWS,
                      seed: int = metrics.SEED, unit: str = "node_id") -> dict:
    """PR-AUC of a minus PR-AUC of b, with the middle 95% of the differences over the same re-draws.
    unit="ring" re-draws whole rings (truth needs a ring column, rings.py)."""
    fa, fb = metrics.join_scores(truth, a), metrics.join_scores(truth, b)
    da = metrics.bootstrap_draws(fa, draws=draws, seed=seed, unit=unit)["pr_auc"]
    db_ = metrics.bootstrap_draws(fb, draws=draws, seed=seed, unit=unit)["pr_auc"]
    low, high = np.nanpercentile(da - db_, [2.5, 97.5])
    return {"difference": metrics.pr_auc(fa["label"], fa["score"]) - metrics.pr_auc(fb["label"], fb["score"]),
            "low": float(low), "high": float(high), "share_of_draws_a_higher": float(np.mean(da > db_))}


def verdict(low: float, high: float, a: str, b: str) -> str:
    """The words that may be used for a paired difference a minus b."""
    if low > 0:
        return f"{a} is clearly higher"
    if high < 0:
        return f"{b} is clearly higher"
    return "no clear difference"


@contextmanager
def opened_once():
    """Inside this block each locked part is opened, checked and logged once; later reads reuse it.

    The first read still needs a reason and still writes its log line (splits.load_split does both).
    """
    original, kept = splits.load_split, {}

    def load(part, *args, **kwargs):
        if part not in splits.LOCKED_PARTS:
            return original(part, *args, **kwargs)
        if not (kwargs.get("unlock_reason") or "").strip():
            raise splits.TestLocked(f"{part!r} is locked: every read needs the approved reason")
        if part not in kept:
            kept[part] = original(part, *args, **kwargs)
        return {k: v.copy() for k, v in kept[part].items()}

    splits.load_split = load
    try:
        yield
    finally:
        splits.load_split = original
