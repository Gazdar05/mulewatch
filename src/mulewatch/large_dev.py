"""Release 3 development on HI-Large: training from pieces, which model scores which day, and ranges measured one day at
a time (docs/hi_large_recipe.md)."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from mulewatch import folds, metrics, rolling


def span(first, last) -> list[str]:
    return [str(d.date()) for d in pd.date_range(first, last)]


# ---------------------------------------------------------------- learning rows that do not fit in memory together

class _Piece(lgb.Sequence):
    """One day of learning rows. All pieces share one place in memory, so only one day is held."""

    batch_size = 100_000

    def __init__(self, i: int, n: int, load, held: dict):
        self.i, self.n, self.load, self.held = i, n, load, held

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, at):
        if self.held.get("i") != self.i:
            self.held.clear()
            x = np.asarray(self.load(self.i), dtype="float64")
            if len(x) != self.n:
                raise ValueError(f"piece {self.i} has {len(x)} rows, expected {self.n}")
            self.held.update(i=self.i, x=x)
        return self.held["x"][at]


def pieces(sizes: list[int], load) -> list[lgb.Sequence]:
    """Data for lgb.Dataset: load(i) gives the rows of piece i. Gives the same tree as one big table."""
    held: dict = {}
    return [_Piece(i, int(n), load, held) for i, n in enumerate(sizes) if n]


# ---------------------------------------------------------------- which model scores which day

def learned_until(scored: str, days: list[str], how: str, delay: int) -> str:
    """The last learning day of the model that scores `scored`."""
    return rolling.learning_days(rolling.trained_on(days, how)[scored], delay, 1, "1900-01-01")[-1]


def models_needed(days: list[str], ways, delays) -> dict[str, list[str]]:
    """{last learning day: the days this model has to score}. Two schedules that stop learning on the same day use the
    same model, so 21 models answer all 12 combinations of two check weeks."""
    out: dict[str, set] = {}
    for how in ways:
        for delay in delays:
            for d in days:
                out.setdefault(learned_until(d, days, how, delay), set()).add(d)
    return {end: sorted(out[end]) for end in sorted(out)}


def hubs_until(busy: pd.DataFrame, last_day) -> set[int]:
    """Accounts that sent more than 200 transfers on one day, up to and including `last_day`. busy: node_id, day, n."""
    b = busy[(busy["day"] <= pd.Timestamp(last_day)) & (busy["n"] > folds.HUB_SENT_A_DAY)]
    return set(b["node_id"].astype(int))


def simplest(means: dict[str, float], gain: float) -> str:
    """means is ordered from simple to complicated. The first one within `gain` of the best wins (a gain of exactly
    `gain` counts as a gain, as in the recipe)."""
    if not all(np.isfinite(v) for v in means.values()):
        raise ValueError("a mean is missing")
    best = max(means.values())
    return next(k for k, v in means.items() if best - v < gain - 1e-12)


# ---------------------------------------------------------------- ranges, one day in memory at a time

def ranges(recipes: dict, truth_of, n_days: int, draws: int = metrics.DRAWS, seed: int = metrics.SEED) -> dict:
    """PR-AUC of every recipe on every day, as it is (row 0) and for `draws` re-draws of whole rings.

    recipes: {name: function of the day's number giving one score table per seed}. truth_of(i): node_id, day, label, ring.
    A ring gets the same count on every day and for every recipe (rolling.unit_draws)."""
    names, values = [], {r: np.empty((draws + 1, n_days)) for r in recipes}
    for i in range(n_days):
        t = truth_of(i).reset_index(drop=True)
        if t["day"].nunique() != 1:
            raise ValueError("one day at a time")
        names.append(str(pd.Timestamp(t["day"].iloc[0]).date()))
        y = t["label"].to_numpy(dtype=float)
        ranked = {r: [metrics._Ranking(metrics.join_scores(t, f)["score"].to_numpy(dtype=float)) for f in of_day(i)] for r, of_day in recipes.items()}
        for k in range(draws + 1):
            w = np.ones(len(t)) if k == 0 else rolling.unit_draws(t["ring"].to_numpy(), k, seed)
            for r, seeds in ranked.items():
                values[r][k, i] = np.mean([metrics._average_precision(s.cumulative(w * y), s.cumulative(w)) for s in seeds])
    return {"days": names, "values": values}


def _table(v: np.ndarray, days: list[str], name: str) -> pd.DataFrame:
    v = np.column_stack([v, v.mean(axis=1)])  # the plain average of the days, as in compare.daily_difference
    low, high = np.nanpercentile(v[1:], [2.5, 97.5], axis=0) if len(v) > 1 else (np.full(v.shape[1], np.nan),) * 2
    return pd.DataFrame({"day": [*days, "all days"], name: v[0], "low": low, "high": high})


def level(seen: dict, recipe: str) -> pd.DataFrame:
    return _table(seen["values"][recipe], seen["days"], "pr_auc")


def difference(seen: dict, a: str, b: str) -> pd.DataFrame:
    return _table(seen["values"][a] - seen["values"][b], seen["days"], "difference")


# ---------------------------------------------------------------- shuffled labels

def shuffled_line(real: float, shuffled, untrained, runs: int = 20) -> dict:
    """The line of docs/hi_large_recipe.md: trees taught with labels in random order may not score higher on average than
    scores that never saw a label, plus 2 standard errors of that difference; the real model beats every shuffled one."""
    s, u = np.asarray(shuffled, dtype=float), np.asarray(untrained, dtype=float)
    if len(s) != runs or len(u) != runs:
        raise ValueError(f"{runs} runs of each kind are needed, got {len(s)} and {len(u)}")
    line = u.mean() + 2 * np.sqrt(s.var(ddof=1) / runs + u.var(ddof=1) / runs)
    return {"real": real, "shuffled_mean": s.mean(), "shuffled_max": s.max(), "untrained_mean": u.mean(), "line": line,
            "passed": bool(s.mean() <= line and real > s.max())}
