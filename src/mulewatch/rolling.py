"""Release 3: labels that arrive late, retraining, and ranges over weeks that do not fit in memory (docs/hi_large_recipe.md)."""

from __future__ import annotations

import numpy as np
import pandas as pd

WAYS = ("never", "weekly", "daily")


def learning_days(trained: str, delay: int, length: int, first: str) -> list[str]:
    """The `length` days a model trained on the morning of `trained` may learn from, if a label takes `delay` extra days.
    The last one is trained - 1 - delay. The model scores `trained` itself and later days."""
    last = pd.Timestamp(trained) - pd.Timedelta(days=1 + delay)
    days = pd.date_range(end=last, periods=length)
    if days[0] < pd.Timestamp(first):
        raise ValueError(f"{length} learning days ending {last.date()} would begin before {first}")
    return [str(d.date()) for d in days]


def trained_on(days: list[str], how: str) -> dict[str, str]:
    """{scored day: day on which its model was trained}. never: once, on the first day. weekly: every 7th day."""
    if how not in WAYS:
        raise ValueError(f"{how!r} is not one of {WAYS}")
    step = {"never": len(days), "weekly": 7, "daily": 1}[how]
    return {d: days[i - i % step] for i, d in enumerate(days)}


def labels_from_alerts(y, on_list) -> tuple[np.ndarray, np.ndarray]:
    """(rows to learn from, their labels) when only accounts on the alert list were checked. Everybody else counts as normal,
    as in a bank that never looked, so missed laundering teaches the model the wrong thing."""
    y, on_list = np.asarray(y), np.asarray(on_list, dtype=bool)
    return np.ones(len(y), dtype=bool), np.where(on_list, y, 0)


def unit_draws(units, draw: int, seed: int) -> np.ndarray:
    """How often each ring is in one re-draw: Poisson with mean 1, made from the ring's own number. The same ring gets the same
    count on every day and for every model, so days can be measured one at a time."""
    x = np.asarray(units).astype("int64").astype("uint64")
    with np.errstate(over="ignore"):  # splitmix64
        x = x + np.uint64(0x9E3779B97F4A7C15) * np.uint64(1 + draw + 1_000_003 * seed)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    u = x.astype("float64") / 2.0**64
    steps = np.cumsum(np.exp(-1.0) / np.cumprod([1, *range(1, 12)]))
    return np.searchsorted(steps, u, side="right").astype("float64")
