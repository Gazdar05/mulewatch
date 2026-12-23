"""Release 3, step A: how much is left to find? Rules and lines: docs/ceiling_definition.md. Uses labels to describe misses, on
learning and set-up days only; nothing here becomes a model input."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mulewatch import metrics

FORMAT_COUNTS = ("cheque_count", "credit_card_count", "cash_count", "wire_count", "bitcoin_count", "ach_out", "ach_in")
NORMAL, USABLE = 0.60, 0.65  # lines on the ROC-AUC range, fixed 2026-12-24 before measuring
NAMES = ("named, already running", "named, new that day", "no named pattern")


def groups(truth: pd.DataFrame) -> pd.Series:
    y, named, old = truth["label"] == 1, truth["listed"].astype(bool), truth["under_way"].astype(bool)
    return pd.Series(np.select([y & named & old, y & named, y], NAMES, default=""), index=truth.index)


def kind(rows: pd.DataFrame) -> pd.Series:
    """Accounts of one kind look alike at first sight: same most used payment type, similar largest amount, similar activity."""
    main = np.argmax(rows[list(FORMAT_COUNTS)].to_numpy(dtype=float), axis=1)
    usd = np.fmax(rows["max_usd_out"].to_numpy(dtype=float), rows["max_usd_in"].to_numpy(dtype=float))
    amount = np.floor(2 * np.log10(np.nan_to_num(usd, nan=0.0).clip(1))).astype(int)  # half powers of ten
    busy = np.digitize(rows["out_count"].to_numpy() + rows["in_count"].to_numpy(), [2, 3, 6, 11, 31])
    return pd.Series(main * 10_000 + amount * 10 + busy, index=rows.index)


def match(rows: pd.DataFrame, positives: np.ndarray, normals: np.ndarray, per: int = 20, seed: int = 0) -> pd.DataFrame:
    """Up to `per` normal accounts of the same kind for every positive, each used once. Columns: row (position), kind."""
    rng, k = np.random.default_rng(seed), kind(rows).to_numpy()
    pool = pd.Series(np.flatnonzero(normals)).groupby(k[normals]).indices
    at, out = np.flatnonzero(normals), []
    for name, n in pd.Series(k[positives]).value_counts().sort_index().items():
        if name in pool:
            have = at[pool[name]]
            out.append(pd.DataFrame({"row": np.sort(rng.choice(have, min(per * n, len(have)), replace=False)), "kind": name}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame({"row": pd.Series(dtype=int), "kind": pd.Series(dtype=int)})


def _weighted_auc(y, rank_codes, w) -> float:
    pos, neg = np.bincount(rank_codes, w * y), np.bincount(rank_codes, w * (1 - y))
    below = np.cumsum(neg) - neg
    return float((pos * (below + neg / 2)).sum() / (pos.sum() * neg.sum()))


def roc_auc(y, score) -> float:
    """The chance that a random positive scores above a random normal account. 0.5 is a coin flip."""
    return _weighted_auc(np.asarray(y, float), np.unique(np.asarray(score, float), return_inverse=True)[1], np.ones(len(y)))


def auc_range(y, score, unit, draws: int = metrics.DRAWS, seed: int = metrics.SEED) -> tuple[float, float]:
    """The middle 95% over re-draws of whole units (rings; a normal account is its own unit)."""
    y, codes = np.asarray(y, float), np.unique(np.asarray(score, float), return_inverse=True)[1]
    u, units = pd.factorize(np.asarray(unit))
    rng = np.random.default_rng(seed)
    got = [_weighted_auc(y, codes, np.bincount(rng.integers(0, len(units), len(units)), minlength=len(units))[u].astype(float)) for _ in range(draws)]
    return tuple(float(v) for v in np.percentile(got, [2.5, 97.5]))


def verdict(low: float, high: float) -> str:
    return "looks normal" if high < NORMAL else "a usable difference" if low > USABLE else "a weak difference"


def perfect_on_named(score, label, listed) -> np.ndarray:
    """The same scores, but every positive with a named pattern stands above everybody else."""
    s = np.asarray(score, float).copy()
    named = (np.asarray(label) == 1) & np.asarray(listed, bool)
    s[named] = s.max() + 1
    return s
