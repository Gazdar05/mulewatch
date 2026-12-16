"""Day 5: the floor. Simple rules, no model, that every later model must beat.

Each rule scores an account by what it did on that day only. The single fact learned from
data is which payment format is riskiest, and it is read from TRAIN rows only. No rule sees a
label of the part it scores, a typology, a role flag or the hub tag.

Every function takes the part name and goes through splits.load_split, so the checksum is
checked and 'test' / 'stress' refuse without an unlock_reason.
"""

from __future__ import annotations

import pandas as pd

from mulewatch import db, splits


def _with_part(con, part: str, sql: str, load: dict, **params) -> pd.DataFrame:
    """Run one SQL file with the account-days of `part` available as wanted_account_days."""
    wanted = splits.load_split(part, **load)["account_days"]
    con.register("wanted_account_days", wanted)
    try:
        out = db.run(con, sql, **params)
    finally:
        con.unregister("wanted_account_days")
    if len(out) != len(wanted):
        raise ValueError(f"{len(out)} rows for {len(wanted)} account-days: database and split differ")
    return out


def truth(con, part: str = "validation", **load) -> pd.DataFrame:
    """Label and reporting tags per account-day, for metrics.evaluate. Never a rule input."""
    return _with_part(con, part, "metrics_eval_frame", load)


def format_risk(con, **load) -> pd.DataFrame:
    """Laundering rate per payment format on TRAIN rows, riskiest first."""
    load = {k: v for k, v in load.items() if k != "unlock_reason"}  # train is never locked
    con.register("train_transactions", splits.load_split("train", **load)["transactions"])
    try:
        return db.run(con, "baselines_format_risk")
    finally:
        con.unregister("train_transactions")


def rule_scores(con, part: str = "validation", **load) -> dict[str, pd.DataFrame]:
    """{rule name: node_id, day, score}. load: out_dir, manifest_path, unlock_reason, log_path."""
    if part in splits.LOCKED_PARTS and not load.get("unlock_reason"):
        splits.load_split(part, **load)  # raises TestLocked before any work is done
    fmt = format_risk(con, **load)["payment_format"].iloc[0]
    c = _with_part(con, part, "baselines_daily_counts", load, risky_format=fmt)
    rules = {
        "random": 0.0 * c["transfers"],  # all tied: the exact average of every random order
        "transfers today": c["transfers"],
        "counterparties today": c["counterparties"],
        f"{fmt} share": c["risky_transfers"] / c["transfers"],
        f"{fmt} count": c["risky_transfers"],
    }
    return {name: c[["node_id", "day"]].assign(score=s.astype(float)) for name, s in rules.items()}


def hubs_first_diagnostic(con, part: str = "validation", **load) -> pd.DataFrame:
    """DIAGNOSTIC, not a rule to beat: 1 for the hub accounts, 0 for everyone else.

    It cheats on purpose (the hub tag describes the whole period). It shows how much of a score
    can come from just naming the same 15 accounts every day.
    """
    t = truth(con, part, **load)
    return t[["node_id", "day"]].assign(score=t["is_hub"].astype(float))
