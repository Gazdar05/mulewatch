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

_BEGIN = re.compile(r"^BEGIN LAUNDERING ATTEMPT - ([A-Z-]+)")
_END = re.compile(r"^END LAUNDERING ATTEMPT")


def parse_patterns(path: str | Path) -> list[tuple[str, str]]:
    """Return (typology, raw transaction line) for every line inside an attempt block."""
    rows: list[tuple[str, str]] = []
    current: str | None = None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        m = _BEGIN.match(line)
        if m:
            current = m.group(1)
        elif _END.match(line):
            current = None
        elif current is not None:
            rows.append((current, line))
    return rows


def summarise(rows: list[tuple[str, str]]) -> Counter:
    """Transaction lines per typology."""
    return Counter(t for t, _ in rows)


def parse_blocks(path: str | Path) -> list[tuple[str, list[list[str]]]]:
    """Return (typology, [csv fields per transaction line]) for each attempt block.

    Fields follow the Trans CSV order: ts, from_bank, from_account, to_bank, to_account, ...
    """
    blocks: list[tuple[str, list[list[str]]]] = []
    current: tuple[str, list[list[str]]] | None = None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        m = _BEGIN.match(line)
        if m:
            current = (m.group(1), [])
        elif _END.match(line):
            if current is not None:
                blocks.append(current)
            current = None
        elif current is not None:
            current[1].append(line.split(","))
    return blocks


def distinct_endpoints(block_rows: list[list[str]]) -> tuple[int, int]:
    """(distinct sender accounts, distinct receiver accounts) in one block."""
    return len({r[2] for r in block_rows}), len({r[4] for r in block_rows})
