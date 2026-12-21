"""Public files never hold an account id: every id the tools returned is replaced before writing (Day 29)."""

from __future__ import annotations

import re


def ids_in(outputs: list) -> set[int]:
    found = set()

    def walk(x, key=None):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, k)
        elif isinstance(x, list):
            for v in x:
                walk(v, key)
        elif key == "node_id" and isinstance(x, int):
            found.add(x)
    walk(outputs)
    return found


def redact(text: str | None, ids: set[int]) -> str | None:
    if text is None:
        return None
    for i in sorted(ids, key=lambda n: -len(str(n))):
        text = re.sub(rf"(?<!\d){i}(?!\d)", "[account id]", text)
    return re.sub(r"(?<![\d.,])\d{5,}(?![\d.,])", "[number of 5+ digits]", text)  # any other long digit run
