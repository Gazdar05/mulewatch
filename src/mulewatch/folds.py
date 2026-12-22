"""Release 2 development on HI-Small: learn on the earlier days, check on the next one (docs/release2_dev.md).

Four checks: Sep 5, 6, 7 and 8. Everything learned from data (currency rates, hubs, later the scaling and the
class weight) uses days BEFORE the check day only. Sep 7-8 were used for tuning in release 1, so all of
these are development scores, never results. Sep 9-18 are never read: any day after Sep 8 is refused.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from mulewatch import db, features, graph, metrics, partners, rings, splits

CHECK_DAYS = ("2022-09-05", "2022-09-06", "2022-09-07", "2022-09-08")
FIRST_LEARN, FIRST_DAY = pd.Timestamp(features.FIRST_LEARN_DAY), pd.Timestamp("2022-09-01")
HUB_SENT_A_DAY = 200  # Sep 1-6: the hubs' busiest days are 997 or more, nobody else is above 40
FIXED_BUDGET = 100  # alerts a day, as in release 1
PER_10K = (5, 50)  # alerts per 10,000 active accounts (100 a day was about 4 per 10,000 in release 1)


class ClosedDay(PermissionError):
    pass


def check_day(day) -> pd.Timestamp:
    day = pd.Timestamp(day)
    if str(day.date()) not in CHECK_DAYS:
        raise ClosedDay(f"{day.date()} is not one of the development days {CHECK_DAYS}")
    return day


def find_hubs(edges: pd.DataFrame, before) -> set[int]:
    """Accounts that sent more than 200 transfers to others on one day before `before`. No label, no bank id."""
    past = edges[(edges["t"] < graph.day_index(before) * graph.DAY_MINUTES) & (edges["src"] != edges["dst"])]
    sent = past.groupby(["src", past["t"] // graph.DAY_MINUTES]).size()
    return set(sent[sent > HUB_SENT_A_DAY].index.get_level_values(0).astype(int))


@dataclass
class Fold:
    day: pd.Timestamp
    rows: pd.DataFrame  # Sep 3 .. day: node_id, day, 40 + 66 columns
    truth: pd.DataFrame  # the same account-days: label and reporting tags, never a model input
    edges: pd.DataFrame  # transfers Sep 1 .. end of day, graph.EDGE_COLUMNS
    hubs: set[int]
    rates: dict[str, float] = field(default_factory=dict)

    def learn_rows(self) -> pd.DataFrame:
        """Rows a model may learn from: Sep 3 to the day before, hubs left out, with the label."""
        r = self.rows[(self.rows["day"] < self.day) & ~self.rows["node_id"].isin(self.hubs)]
        return r.merge(self.truth[["node_id", "day", "label"]], on=["node_id", "day"], validate="one_to_one")

    def check_rows(self) -> pd.DataFrame:
        """Every active account of the check day, hubs included, without a label."""
        return self.rows[self.rows["day"] == self.day].reset_index(drop=True)

    def check_truth(self) -> pd.DataFrame:
        return self.truth[self.truth["day"] == self.day].reset_index(drop=True)


def build(con, day, patterns_path, split_files: dict, extra_partner_columns: bool = True) -> Fold:
    """Everything one check needs, from transfers up to the end of `day` only."""
    day = check_day(day)
    end = day + pd.Timedelta(days=1)
    con.execute("SET threads = 8")
    tx = pd.concat([splits.load_split(p, **split_files)["transactions"] for p in ("train", "validation")])
    con.register("open_rows", tx[["row_id"]])
    try:
        ts = con.execute("SELECT row_id, ts FROM transactions JOIN open_rows USING (row_id) WHERE ts < ?", [end]).df()
    finally:
        con.unregister("open_rows")
    con.register("train_transactions", ts.loc[ts["ts"] < day, ["row_id"]])  # rates: days before the check day only
    try:
        r = db.run(con, "features_fx_rates")
        banks = db.run(con, "features_bank_sizes", count_end=features.BANK_COUNT_END)
    finally:
        con.unregister("train_transactions")
    rates = {c: float(v) for c, v in zip(r["currency"], r["usd"])}
    banks["size_bin"] = banks["accounts"].astype("int64").map(features.size_bin).astype("int64")
    days = pd.concat([splits.load_split(p, **split_files)["account_days"] for p in ("train", "validation")])
    days["day"] = pd.to_datetime(days["day"])
    wanted = days[(days["day"] >= FIRST_LEARN) & (days["day"] <= day)]
    con.register("wanted_account_days", wanted)
    con.register("fx_rates", pd.DataFrame({"currency": list(rates), "usd": list(rates.values())}))
    con.register("bank_sizes", banks[["bank", "size_bin"]])
    try:
        rows = db.run(con, "features_account_day", data_start=features.DATA_START)
        truth = db.run(con, "metrics_eval_frame").drop(columns=["continuing", "is_hub"])
    finally:
        for name in ("wanted_account_days", "fx_rates", "bank_sizes"):
            con.unregister(name)
    for f in (rows, truth):
        f["day"] = pd.to_datetime(f["day"])
    if not len(rows) == len(truth) == len(wanted):
        raise ValueError("database and split differ")
    rows[list(features.FEATURES)] = rows[list(features.FEATURES)].astype("float64")
    edges = graph.edge_frame(con, ts[["row_id"]], rates)
    hubs = find_hubs(edges, day)
    if extra_partner_columns:
        con.execute("SET threads = 1")  # the same order of adding every time, so the same last digits
        parts = []
        for d in sorted(rows["day"].unique()):
            own = rows[rows["day"] == d]
            parts.append(own[["node_id", "day"]].merge(partners.build(con, graph.window_edges(edges, d), own, d),
                                                       on="node_id", how="left", validate="one_to_one"))
        rows = rows.merge(pd.concat(parts), on=["node_id", "day"], how="left", validate="one_to_one")
    links = rings.laundering_links(con, patterns_path, until=end)
    today = links[links["day"] == day]
    old = set(today.loc[today["started"] < day, "from_node"]) | set(today.loc[today["started"] < day, "to_node"])
    is_today = truth["day"] == day
    truth["is_hub"] = truth["node_id"].isin(hubs)
    truth["under_way"] = is_today & (truth["label"] == 1) & truth["node_id"].isin(old)
    truth["ring"] = -1
    truth.loc[is_today, "ring"] = rings.ring_ids(truth.loc[is_today, "node_id"], today, hubs).to_numpy()
    return Fold(day, rows, truth, edges, hubs, rates)


def scaled_budget(active: int, per_10k: int) -> int:
    return max(1, round(active * per_10k / 10_000))


def measure(check_truth: pd.DataFrame, scores: pd.DataFrame, draws: int = metrics.DRAWS) -> dict:
    """One check day: PR-AUC with its ring-based range, and precision and recall at three daily budgets."""
    f = metrics.join_scores(check_truth, scores)
    if f["day"].nunique() != 1:
        raise ValueError("one check day at a time")
    y, s, n = f["label"].to_numpy(), f["score"].to_numpy(dtype=float), len(f)
    nohub = ~f["is_hub"].to_numpy(dtype=bool)
    out = {"active": n, "positives": int(y.sum()), "base_rate": float(y.mean()), "pr_auc": metrics.pr_auc(y, s),
           "pr_auc_no_hubs": metrics.pr_auc(y[nohub], s[nohub]), "largest_score": float(s.max()), "lowest_score": float(s.min())}
    if draws:
        low, high = pd.Series(metrics.bootstrap_draws(f, draws=draws, unit="ring")["pr_auc"]).quantile([0.025, 0.975])
        out |= {"pr_auc_low": float(low), "pr_auc_high": float(high)}
    for name, k in (("100", FIXED_BUDGET), *((f"{p}_per_10k", scaled_budget(n, p)) for p in PER_10K)):
        hits = metrics.top_k_hits(y, s, k)
        out |= {f"alerts_{name}": k, f"precision_{name}": hits / k, f"recall_{name}": hits / y.sum()}
    return out
