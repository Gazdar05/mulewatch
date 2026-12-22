"""Day 5: the ruler. Every scorer (simple rule, tree model, GNN) is measured by this file.

Definitions in plain language are in docs/metrics_definition.md. Input: one row per
account-day with node_id, day and score (higher = more suspicious). Accounts with the same
score are always treated as one group, so the order of the rows can never change a result.
No database access here, and nothing is learned from the data except the F1 cut-off, which
is chosen on VALIDATION and then frozen.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

KS = (50, 100, 200)  # alerts per day; 100 is the main budget
MAIN_K = 100
DRAWS, SEED = 200, 20261216
GROUPS = {"listed": ("listed", True), "unlisted": ("listed", False),
          "continuing": ("continuing", True), "other": ("continuing", False)}


class _Ranking:
    """Rows sorted from highest to lowest score, with the end of each group of equal scores."""

    def __init__(self, scores):
        s = np.asarray(scores, dtype=float)
        self.order = np.argsort(-s, kind="stable")
        ranked = s[self.order]
        self.ends = np.flatnonzero(np.append(ranked[1:] != ranked[:-1], True))
        self.cutoffs = ranked[self.ends]

    def cumulative(self, values) -> np.ndarray:
        """Running total of `values` down the ranking, read at the end of each group."""
        return np.cumsum(np.asarray(values, dtype=float)[self.order])[self.ends]


def _average_precision(hits: np.ndarray, flagged: np.ndarray) -> float:
    if hits[-1] == 0:
        return float("nan")
    precision = np.divide(hits, flagged, out=np.zeros_like(hits), where=flagged > 0)
    return float(np.sum(np.diff(hits, prepend=0.0) * precision) / hits[-1])


def _hits_in_top(hits: np.ndarray, flagged: np.ndarray, k: int) -> float:
    i = int(np.searchsorted(flagged, k))  # the group in which the list becomes full
    if i == len(flagged):
        return float(hits[-1])  # fewer than k accounts: all are on the list
    hits_before, flagged_before = (hits[i - 1], flagged[i - 1]) if i else (0.0, 0.0)
    share = (k - flagged_before) / (flagged[i] - flagged_before)
    return float(hits_before + share * (hits[i] - hits_before))


def pr_auc(labels, scores) -> float:
    """Average precision: 1.0 is perfect, the base rate is what random guessing gets."""
    r = _Ranking(scores)
    return _average_precision(r.cumulative(labels), r.cumulative(np.ones(len(r.order))))


def best_f1(labels, scores) -> tuple[float, float]:
    """(best F1, cut-off): flag every account with score >= cut-off."""
    r = _Ranking(scores)
    hits, flagged = r.cumulative(labels), r.cumulative(np.ones(len(r.order)))
    f1 = 2 * hits / (flagged + hits[-1])
    i = int(np.argmax(f1))
    return float(f1[i]), float(r.cutoffs[i])


def f1_at(labels, scores, cutoff: float) -> float:
    """F1 when every account with score >= cutoff is flagged."""
    y, flagged = np.asarray(labels), np.asarray(scores, dtype=float) >= cutoff
    total = flagged.sum() + y.sum()
    return float(2 * y[flagged].sum() / total) if total else float("nan")


def _chance_on_list(scores, k: int) -> np.ndarray:
    """Per row, the chance of being on the list of k. Tied accounts share the last places."""
    r = _Ranking(scores)
    sizes = np.diff(r.ends, prepend=-1)
    before = r.ends + 1 - sizes
    chance = np.empty(len(r.order))
    chance[r.order] = np.repeat(np.clip((k - before) / sizes, 0, 1), sizes)
    return chance


def top_k_hits(labels, scores, k: int) -> float:
    """Positives expected in the k highest scores (can be a fraction when scores are tied)."""
    return float(np.sum(np.asarray(labels) * _chance_on_list(scores, k)))


def top_k_per_day(frame: pd.DataFrame, k: int = MAIN_K) -> pd.DataFrame:
    """One row per day. ceiling = the best recall any scorer could reach with k alerts."""
    rows = []
    for day, d in frame.groupby("day"):
        positives, on_list = int(d["label"].sum()), min(k, len(d))
        hits, best = top_k_hits(d["label"], d["score"], k), min(on_list, positives)
        rows.append({"day": day, "active": len(d), "positives": positives, "hits": hits,
                     "precision": hits / on_list,
                     "recall": hits / positives if positives else np.nan,
                     "ceiling": best / positives if positives else np.nan,
                     "share_of_best": hits / best if best else np.nan})
    return pd.DataFrame(rows)


def join_scores(truth: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """Attach scores to the truth rows by (node_id, day). Refuses anything but an exact match."""
    key = ["node_id", "day"]
    if scores.duplicated(key).any():
        raise ValueError("some account-days are scored more than once")
    if len(scores) != len(truth):
        raise ValueError(f"{len(scores)} scores for {len(truth)} account-days")
    out = truth.merge(scores[key + ["score"]], on=key, how="left", validate="one_to_one")
    if not np.isfinite(out["score"].to_numpy(dtype=float)).all():
        raise ValueError("some account-days of this part have no usable score")
    return out


def bootstrap_draws(frame: pd.DataFrame, k: int = MAIN_K, draws: int = DRAWS,
                    seed: int = SEED, unit: str = "node_id") -> dict[str, np.ndarray]:
    """Re-score on random re-draws of the ACCOUNTS. All days of a drawn account come along,
    because an account that is active on both days is not two independent pieces of evidence.
    unit="ring" (release 2) re-draws whole rings instead (rings.py): accounts that launder together are
    not independent evidence either."""
    rng = np.random.default_rng(seed)
    codes, accounts = pd.factorize(frame[unit])
    y = frame["label"].to_numpy(dtype=float)
    whole = _Ranking(frame["score"])
    days = [(m, _Ranking(frame["score"].to_numpy()[m]))
            for m in (np.flatnonzero(frame["day"] == d) for d in sorted(frame["day"].unique()))]
    out = {"pr_auc": np.empty(draws), "hits": np.empty(draws)}
    for i in range(draws):
        times = np.bincount(rng.integers(0, len(accounts), len(accounts)), minlength=len(accounts))
        w = times[codes].astype(float)
        out["pr_auc"][i] = _average_precision(whole.cumulative(w * y), whole.cumulative(w))
        out["hits"][i] = np.mean([_hits_in_top(r.cumulative((w * y)[m]), r.cumulative(w[m]), k)
                                  for m, r in days])
    return out


def bootstrap(frame: pd.DataFrame, k: int = MAIN_K, draws: int = DRAWS, seed: int = SEED) -> dict:
    """The middle 95% of the re-draws: PR-AUC, and hits per day in the top k."""
    out = {}
    for name, values in bootstrap_draws(frame, k, draws, seed).items():
        low, high = np.nanpercentile(values, [2.5, 97.5])
        out[f"{name}_low"], out[f"{name}_high"] = float(low), float(high)
    return out


def _full_view(frame: pd.DataFrame, cutoff: float, ks, draws: int, seed: int) -> dict:
    positives = int(frame["label"].sum())
    row = {"rows": len(frame), "positives": positives, "base_rate": positives / len(frame),
           "pr_auc": pr_auc(frame["label"], frame["score"]),
           "f1": f1_at(frame["label"], frame["score"], cutoff), "f1_cutoff": cutoff,
           "flagged_at_cutoff": int((frame["score"] >= cutoff).sum())}
    for k in ks:
        t = top_k_per_day(frame, k)
        hits, best = t["hits"].sum(), (t["ceiling"] * t["positives"]).sum()
        row |= {f"hits_{k}": hits, f"precision_{k}": hits / t["active"].clip(upper=k).sum(),
                f"recall_{k}": hits / positives if positives else np.nan,
                f"ceiling_{k}": best / positives if positives else np.nan}
    if draws:
        b = bootstrap(frame, MAIN_K, draws, seed)
        row |= {"pr_auc_low": b["pr_auc_low"], "pr_auc_high": b["pr_auc_high"],
                f"hits_per_day_{MAIN_K}_low": b["hits_low"], f"hits_per_day_{MAIN_K}_high": b["hits_high"]}
    return row


def evaluate(truth: pd.DataFrame, scores: pd.DataFrame, part: str = "validation",
             cutoff: float | None = None, ks=KS, draws: int = DRAWS, seed: int = SEED,
             known=None) -> pd.DataFrame:
    """Every metric, one row per view: all, each day, no hubs, and four groups of positives.

    truth: node_id, day, label, is_hub, listed, continuing. The last three are used only here,
    for reporting. "no hubs" removes the hubs and refills the list. The group views say which
    positives were found, so they report only the share found, never precision or PR-AUC.

    known (Day 9): node_ids that were positive in the days a model learned from. When given, four
    more views: "new accounts" and "new accounts, no hubs" drop every row of a known account and
    refill the list; "known" and "new" give the share of those positives found. A model that only
    recognises accounts it has seen before scores well on "known" and poorly on "new accounts".
    """
    if part == "stress":
        raise ValueError("the stress part is nearly all positive; use stress_recall")
    frame = join_scores(truth, scores)
    if cutoff is None:
        if part != "validation":
            raise ValueError("the F1 cut-off is chosen on validation only; pass the frozen cut-off")
        cutoff = best_f1(frame["label"], frame["score"])[1]
    rows = [{"view": "all"} | _full_view(frame, cutoff, ks, draws, seed)]
    for day, d in frame.groupby("day"):
        rows.append({"view": str(pd.Timestamp(day).date())} | _full_view(d, cutoff, ks, 0, seed))
    no_hubs = frame[~frame["is_hub"]]
    rows.append({"view": "no hubs"} | _full_view(no_hubs, cutoff, ks, draws, seed))
    groups = dict(GROUPS)
    if known is not None:
        frame = frame.assign(known=frame["node_id"].isin(set(known)))
        new = frame[~frame["known"]]
        rows.append({"view": "new accounts"} | _full_view(new, cutoff, ks, draws, seed))
        rows.append({"view": "new accounts, no hubs"} | _full_view(new[~new["is_hub"]], cutoff, ks, draws, seed))
        groups |= {"known": ("known", True), "new": ("known", False)}

    on_list = {k: pd.concat([pd.Series(_chance_on_list(d["score"], k), index=d.index)
                             for _, d in frame.groupby("day")]) for k in ks}
    for name, (column, value) in groups.items():
        g = frame[(frame["label"] == 1) & (frame[column] == value)]
        row = {"view": name, "positives": len(g), "f1_cutoff": cutoff}
        for k in ks:
            row[f"hits_{k}"] = on_list[k][g.index].sum()
            row[f"recall_{k}"] = row[f"hits_{k}"] / len(g) if len(g) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def stress_recall(truth: pd.DataFrame, scores: pd.DataFrame, cutoff: float) -> float:
    """Stress part only: the share of its positives flagged at the frozen F1 cut-off."""
    frame = join_scores(truth, scores)
    return float((frame.loc[frame["label"] == 1, "score"] >= cutoff).mean())
