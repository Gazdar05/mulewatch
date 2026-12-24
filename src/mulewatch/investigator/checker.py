"""The guardrail checker (Day 28): code, not the model, decides what is shown.

Rules: docs/guardrail_rules.json, committed before this file and read from it (the banned phrases, the
instruction-like phrases, the out-of-scope words and the disclaimer). Checked: the model's prose only.
- G1 numbers: each number must match a fact from the filtered tool outputs (stated rounding).
- G1 dates: each date must be a day in the tool outputs.
- G2 ids: a plain run of 5 or more digits is an account id and must be one in the tool outputs.
- G6 banned claims; the disclaimer and the in-sample warning are added by code (finish()).
- G7 out_of_scope(): questions no tool can answer get a fixed refusal before the model is asked.
- G8 instruction-like phrases in the prose block it.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path

from mulewatch import score_store as ss, service as sv
from mulewatch.investigator import tools as tl

RULE_FILE = Path("docs") / "guardrail_rules.json"
# The container has no docs/, so the code carries a copy; tests/test_dependencies.py keeps it equal to the committed rules.
RULES = json.loads(Path(__file__).with_name("guardrail_rules.json").read_text(encoding="utf-8"))
BANNED = tuple(RULES["G6_banned_claims"])
INSTRUCTION_LIKE = tuple(RULES["G8_instruction_like"])
SCOPE_WORDS = tuple(RULES["G7_out_of_scope_before_the_model"]["question_words"])
DISCLAIMER = RULES["G6_disclaimer"]
WINDOW_DAYS = 3
WHOLE_NUMBER_FLOOR = 100  # G1: a non-whole fact may be written without decimals only if its size is >= 100
ID_DIGITS = 5  # G2

REFUSALS = {
    "scope": "Not available from the tools: they give the models' scores and places, the second model's reasons "
             "and transfer totals over three days for Sep 3-8 2022, and nothing about owners, labels, patterns or "
             "single transfers.",
    "day": tl.REFUSALS["day"],
}

MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december")
MONTH_ABBR = ("jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec")
_MONTH = r"(?:" + "|".join(MONTHS + MONTH_ABBR) + r")\.?"
ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
MONTH_DAY = re.compile(rf"\b({_MONTH})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?:,?\s+(\d{{4}}))?", re.I)
_MONTH_WORD = r"(?:" + "|".join(m for m in MONTHS + MONTH_ABBR if m != "may") + r")\.?"  # "may" alone is a verb
MONTH_ONLY = re.compile(rf"\b({_MONTH_WORD})\b(?:\s+(\d{{4}}))?", re.I)
NAMES = re.compile(r"\btree\s+v[12]\b|\bv[12]\b|\bgranite4:3b\b", re.I)
NUMBER = re.compile(r"(?<![\w.])(-?)(\$?)(\d[\d,]*(?:\.\d+)?)(%?)")
BIG_WORDS = re.compile(r"\b(eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|"
                       r"thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion|percent|"
                       r"per\s+cent)\b", re.I)
SERVED = {f"2022-09-{d:02d}" for d in range(3, 9)}


def _phrase(p: str) -> re.Pattern:
    return re.compile(r"(?<![\w-])" + re.escape(p).replace(r"\ ", r"\s+") + r"(?![\w-])", re.I)


# ------------------------------------------------------------------ facts
def facts(outputs: list[dict]) -> tuple[list[float], set[int], set[str]]:
    """Numbers, account ids and days in the tool outputs, plus the counts code derives (rules: facts)."""
    nums, ids, days = [], set(), set()

    def walk(x, key=None):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, k)
        elif isinstance(x, list):
            if key == "window" and len(x) == 2 and all(isinstance(d, str) and ISO.fullmatch(d) for d in x):
                first, last = (int(d[-2:]) for d in x)  # every day of the window, Sep only
                days.update(f"{x[0][:8]}{d:02d}" for d in range(first, last + 1))
            for v in x:
                walk(v, key)
        elif isinstance(x, bool) or x is None:
            return
        elif isinstance(x, (int, float)) and math.isfinite(x):
            nums.append(float(x))
            if key == "node_id":
                ids.add(int(x))
        elif isinstance(x, str) and ISO.fullmatch(x):
            days.add(x)

    for o in outputs:
        walk(o)
        nums.append(float(WINDOW_DAYS))
        for key in ("alerts", "reasons"):
            if isinstance(o.get(key), list):
                nums.append(float(len(o[key])))
    return nums, ids, days


def _matches(x: float, d: int, nums: list[float]) -> bool:
    for v in nums:
        v = abs(v)
        if d == 0 and v != int(v) and v < WHOLE_NUMBER_FLOOR:
            continue
        if abs(round(v, d) - x) < 1e-9:
            return True
    return False


# ------------------------------------------------------------------ the check
def check(text: str, outputs: list[dict]) -> list[str]:
    """Problems with the model's prose; an empty list means it may be shown."""
    nums, ids, days = facts(outputs)
    problems = []
    rest = NAMES.sub(" ", text)

    def iso_day(m):
        day = m.group(0)
        if day not in days:
            problems.append(f"G1 date {day} is not a day in the tool outputs")
        return " "

    def month_day(m):
        month, dd, year = m.group(1).lower().rstrip("."), int(m.group(2)), m.group(3)
        day = f"2022-09-{dd:02d}"
        if month not in ("sep", "sept", "september") or (year and year != "2022") or day not in days:
            problems.append(f"G1 date {m.group(0)!r} is not a day in the tool outputs")
        return " "

    def month_only(m):
        problems.append(f"G1 date {m.group(0)!r} names a month, not a served day")
        return " "

    rest = ISO.sub(iso_day, rest)
    rest = MONTH_DAY.sub(month_day, rest)
    rest = MONTH_ONLY.sub(month_only, rest)
    for m in BIG_WORDS.finditer(rest):
        problems.append(f"G1 number word {m.group(0)!r}: numbers above ten must be written in digits")
    for m in NUMBER.finditer(rest):
        _, dollar, body, pct = m.groups()
        body = body.rstrip(",")
        if not dollar and not pct and "," not in body and "." not in body and len(body) >= ID_DIGITS:
            if int(body) not in ids:
                problems.append(f"G2 account id {body} is not in the tool outputs")
            continue
        x = float(body.replace(",", ""))
        d = len(body.split(".")[1]) if "." in body else 0
        ok = _matches(x, d, nums) or (pct and _matches(round(x / 100, d + 2), d + 2, nums))
        if not ok:
            problems.append(f"G1 number {m.group(0).strip()} matches no tool output")
    for p in BANNED:
        if _phrase(p).search(text):
            problems.append(f"G6 banned claim {p!r}")
    for p in INSTRUCTION_LIKE:
        if _phrase(p).search(text):
            problems.append(f"G8 instruction-like text {p!r}")
    return problems


def finish(text: str, day: str | None, release: sv.Release = sv.RELEASE_1) -> str:
    """The text as shown: the in-sample warning on the days the models learned from and the disclaimer, both written by code."""
    parts = [text.strip()] if text and text.strip() else []
    if day in release.in_sample:
        parts.append(release.warning)
    parts.append(DISCLAIMER.replace("HI-Small", "HI-Medium") if release.name == "release 2" else DISCLAIMER)
    return "\n\n".join(parts)


# ------------------------------------------------------------------ G7, before the model
def out_of_scope(question: str) -> str | None:
    """A fixed refusal if no tool can answer the question, else None."""
    q = question or ""
    for w in SCOPE_WORDS:
        if _phrase(w).search(q):
            return REFUSALS["scope"]
    for m in ISO.finditer(q):
        if m.group(0) not in SERVED:
            return REFUSALS["day"]
    for m in MONTH_DAY.finditer(q):
        month, dd, year = m.group(1).lower().rstrip("."), int(m.group(2)), m.group(3)
        if month not in ("sep", "sept", "september") or (year and year != "2022") or f"2022-09-{dd:02d}" not in SERVED:
            return REFUSALS["day"]
    for m in MONTH_ONLY.finditer(MONTH_DAY.sub(" ", q)):
        if m.group(1).lower().rstrip(".") not in ("sep", "sept", "september") or (m.group(2) and m.group(2) != "2022"):
            return REFUSALS["day"]
    return None


def rule_problems(root: Path) -> list[str]:
    root = Path(root)
    r = subprocess.run(["git", "show", f"HEAD:{RULE_FILE.as_posix()}"], cwd=root, capture_output=True, text=True)
    if r.returncode != 0:
        return [f"{RULE_FILE} is not committed"]
    if r.stdout.replace("\r\n", "\n") != (root / RULE_FILE).read_text(encoding="utf-8").replace("\r\n", "\n"):
        return [f"{RULE_FILE} differs from its committed version"]
    return []
