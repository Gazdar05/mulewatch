"""Parse IBM AMLworld '*_Patterns.txt': blocks of laundering transactions per typology.

Block format (checked against HI-Small_Patterns.txt on 2026-12-15):
    BEGIN LAUNDERING ATTEMPT - <TYPOLOGY>[: detail]
    <transaction line in the same column order as the Trans CSV>
    ...
    END LAUNDERING ATTEMPT - <TYPOLOGY>
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pandas as pd

_BEGIN = re.compile(r"^BEGIN LAUNDERING ATTEMPT - ([A-Z-]+)")
_END = re.compile(r"^END LAUNDERING ATTEMPT")


# Trans CSV column order, using the same names as the `transactions` table.
COLUMNS = ["ts", "from_bank", "from_account", "to_bank", "to_account", "amount_received",
           "receiving_currency", "amount_paid", "payment_currency", "payment_format",
           "is_laundering"]


def parse_blocks(path: str | Path) -> list[tuple[str, list[list[str]]]]:
    """Return (typology, [csv fields per transaction line]) for each attempt block.

    Raises ValueError on a malformed file instead of silently dropping lines.
    """
    blocks: list[tuple[str, list[list[str]]]] = []
    current: tuple[str, list[list[str]]] | None = None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        m = _BEGIN.match(line)
        if m:
            if current is not None:
                raise ValueError("BEGIN found inside an open block")
            current = (m.group(1), [])
        elif current is None:
            raise ValueError(f"line outside any block: {line[:60]!r}")
        elif _END.match(line):
            blocks.append(current)
            current = None
        else:
            current[1].append(line.split(","))
    if current is not None:
        raise ValueError("file ends inside an open block")
    return blocks


def parse_patterns(path: str | Path) -> list[tuple[str, str]]:
    """Return (typology, raw transaction line) for every line inside an attempt block."""
    return [(typ, ",".join(row)) for typ, rows in parse_blocks(path) for row in rows]


def summarise(rows: list[tuple[str, str]]) -> Counter:
    """Transaction lines per typology."""
    return Counter(t for t, _ in rows)


def distinct_endpoints(block_rows: list[list[str]]) -> tuple[int, int]:
    """(distinct senders, distinct receivers) in one block; account key = (bank, account)."""
    return len({(r[1], r[2]) for r in block_rows}), len({(r[3], r[4]) for r in block_rows})


def to_frame(blocks: list[tuple[str, list[list[str]]]]) -> pd.DataFrame:
    """One typed row per pattern transaction, plus `attempt_id` and `typology`."""
    df = pd.DataFrame(
        [[i, typ, *row] for i, (typ, rows) in enumerate(blocks) for row in rows],
        columns=["attempt_id", "typology", *COLUMNS],
    )
    df["ts"] = pd.to_datetime(df["ts"], format="%Y/%m/%d %H:%M")
    return df.astype({"amount_received": float, "amount_paid": float, "is_laundering": int})


def tag_laundering(laundering: pd.DataFrame, pattern_rows: pd.DataFrame) -> pd.DataFrame:
    """Left-join typology and attempt_id onto laundering rows, matching all 11 raw columns.

    Rows that belong to no listed attempt get a missing typology. Raises if a pattern
    transaction is listed twice, because the match would then be ambiguous.
    """
    return laundering.astype({"is_laundering": int}).merge(
        pattern_rows, on=COLUMNS, how="left", validate="many_to_one"
    )


def summary_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Per typology: attempts, transactions, and transactions per attempt (min/median/max)."""
    sizes = frame.groupby(["typology", "attempt_id"]).size().rename("n").reset_index()
    out = sizes.groupby("typology")["n"].agg(
        attempts="size", transactions="sum", min_per_attempt="min",
        median_per_attempt="median", max_per_attempt="max",
    )
    return out.astype({"transactions": int, "min_per_attempt": int, "max_per_attempt": int})


def pick_example(blocks: list[tuple[str, list[list[str]]]], typology: str,
                 target_edges: int) -> list[list[str]]:
    """The attempt of this typology whose size is closest to target_edges (first one on ties)."""
    same = [rows for typ, rows in blocks if typ == typology]
    if not same:
        raise ValueError(f"no attempts of type {typology!r}")
    return min(same, key=lambda rows: abs(len(rows) - target_edges))

