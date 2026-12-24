"""In-house drift check (Day 24): PSI and the Kolmogorov-Smirnov statistic D, written out in numpy.

The rule (docs/drift_rule.json) was committed before any drift number was computed and must be
unchanged since its commit. Cut points are fitted on the reference (training days) only and applied
unchanged to every comparison. Reporting only: nothing here changes a model, a feature or a threshold.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

RULE_FILE = Path("docs") / "drift_rule.json"
SMOOTHING = 0.0001  # every bin share is raised to at least this before the log (rule: psi.smoothing)
PSI_MODERATE, PSI_LARGE, KS_NOTABLE = 0.10, 0.25, 0.10


def _values(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


def fit_edges(reference) -> np.ndarray:
    """Cut points: the 10th to 90th percentiles of the reference's non-empty values, duplicates removed."""
    x = _values(reference)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.array([])
    return np.unique(np.quantile(x, np.linspace(0.1, 0.9, 9)))


def bin_shares(values, edges) -> np.ndarray:
    """Shares per bin: (-inf, e1], (e1, e2], ..., (ek, inf), then the empty (NaN) bin last."""
    x = _values(values)
    empty = np.isnan(x)
    idx = np.searchsorted(edges, x[~empty], side="left")  # x == edge goes to the bin ending at that edge
    counts = np.bincount(idx, minlength=len(edges) + 1).astype(float)
    counts = np.append(counts, empty.sum())
    return counts / len(x) if len(x) else counts


def psi(reference, compared, edges) -> float:
    p = np.maximum(bin_shares(reference, edges), SMOOTHING)
    q = np.maximum(bin_shares(compared, edges), SMOOTHING)
    return float(np.sum((q - p) * np.log(q / p)))


def ks_d(a, b) -> float:
    """Largest gap between the empirical distribution functions of the non-empty values of a and b."""
    a, b = _values(a), _values(b)
    a, b = np.sort(a[~np.isnan(a)]), np.sort(b[~np.isnan(b)])
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    grid = np.concatenate([a, b])
    fa = np.searchsorted(a, grid, side="right") / len(a)
    fb = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.max(np.abs(fa - fb)))


def psi_label(value: float) -> str:
    if value > PSI_LARGE:
        return "large"
    return "moderate" if value >= PSI_MODERATE else "small"


def ks_label(value: float) -> str:
    return "notable" if value > KS_NOTABLE else "-"


def drift_table(reference: pd.DataFrame, compared: pd.DataFrame, columns) -> pd.DataFrame:
    rows = []
    for c in columns:
        ref, cmp_ = _values(reference[c]), _values(compared[c])
        p, d = psi(ref, cmp_, fit_edges(ref)), ks_d(ref, cmp_)
        rows.append({"column": c, "psi": p, "psi_label": psi_label(p), "ks_d": d, "ks_label": ks_label(d),
                     "empty_share_reference": float(np.isnan(ref).mean()),
                     "empty_share_compared": float(np.isnan(cmp_).mean()),
                     "rows_reference": len(ref), "rows_compared": len(cmp_)})
    return pd.DataFrame(rows)


def _kind(day: pd.Timestamp) -> str:
    return "Friday" if day.dayofweek == 4 else "weekend" if day.dayofweek > 4 else "working day"


def fair_partner(day: str, days) -> str | None:
    """The earlier day to compare with: the same weekday a week before, else the latest earlier day of the same kind.
    Fridays count as their own kind: Friday Sep 9 had half as many accounts again as other working days and far fewer right alerts."""
    d, earlier = pd.Timestamp(day), sorted(pd.Timestamp(x) for x in days if pd.Timestamp(x) < pd.Timestamp(day))
    week = d - pd.Timedelta(days=7)
    same = [week] if week in earlier else [x for x in earlier if _kind(x) == _kind(d)]
    return str(same[-1].date()) if same else None


def alert_table(scores: dict, cutoff: float, per_10k: int) -> pd.DataFrame:
    """Per day, without any label: active accounts, alerts by budget, accounts over the fixed cut-off, and how far the scores
    moved since a fair earlier day. A day can look normal in every input and still flood the investigators."""
    out = []
    for day in sorted(scores):
        s, before = _values(scores[day]), fair_partner(day, scores)
        row = {"day": day, "kind": _kind(pd.Timestamp(day)), "active": len(s), "budget": round(len(s) * per_10k / 10_000), "over_cutoff": int((s >= cutoff).sum()),
               "compared_with": before, "over_cutoff_change": None, "score_psi": None, "score_label": "no fair earlier day"}
        if before:
            old = _values(scores[before])
            p, was = psi(old, s, fit_edges(old)), max(1, int((old >= cutoff).sum()))
            row |= {"over_cutoff_change": row["over_cutoff"] / was, "score_psi": p, "score_label": psi_label(p)}
        out.append(row)
    return pd.DataFrame(out)


def rule_text_problems(committed: str | None, now: str) -> list[str]:
    if committed is None:
        return [f"{RULE_FILE} is not committed"]
    if committed.replace("\r\n", "\n") != now.replace("\r\n", "\n"):
        return [f"{RULE_FILE} differs from its committed version"]
    return []


def rule_problems(root: Path) -> list[str]:
    root = Path(root)
    r = subprocess.run(["git", "show", f"HEAD:{RULE_FILE.as_posix()}"], cwd=root, capture_output=True, text=True)
    committed = r.stdout if r.returncode == 0 else None
    return rule_text_problems(committed, (root / RULE_FILE).read_text(encoding="utf-8"))
