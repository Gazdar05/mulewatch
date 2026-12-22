"""The investigator's evaluation scorer (Days 30-31).

- The 40 questions are read only if their file matches the frozen sha256 (docs/investigator_questions.sha256).
- Expected answers are computed by code from the same tools, by field, at scoring time. If the tools
  refuse (for example a shared place), the expected answer is that fixed refusal.
- A fact passes only if the model chose the right tool, the answer is shown, names the expected value
  (numbers under the checker's rounding rule, column names as text), ends with the disclaimer and, on
  Sep 3-6, carries the in-sample warning. Numbers that only repeat the question (dates, the GNN place, the
  3-day window) are not an answer, and naming several columns is not one either (audit of 2026-12-22: the
  first scorer passed two wrong answers on "place 1" and "Sep 7"). A list passes if every account the alerts tool returns is named. A refusal passes if it is
  the expected one.
- The tuning half gets at most 3 prompt rounds. The held-out half is refused unless its own row is in the
  validation-use log, which only Zayyan's approval adds.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from mulewatch import score_store as ss
from mulewatch.investigator import checker as ck, tools as tl

QUESTIONS = Path("docs") / "investigator_questions.json"
HASH_FILE = Path("docs") / "investigator_questions.sha256"
MAX_ROUNDS = 3
HELD_OUT_ROW = re.compile(r"^\| \d+ \| [^|]+ \| [^|]*investigator HELD-OUT run", re.M)
NUMBER = re.compile(r"(?<![\w.])-?\$?(\d[\d,]*(?:\.\d+)?)")


_NTH = r"\d+(?:st|nd|rd|th)?"
CONTEXT = (ck.ISO, ck.MONTH_DAY, re.compile(r"\b\d+-day\b", re.I),
           re.compile(rf"\bGNN(?:'s)?\s+(?:place|rank|position)(?:\s+(?:of|is))?\s+{_NTH}", re.I),
           re.compile(rf"\b(?:ranked|placed|rank|place)\s+{_NTH}\s+by\s+(?:the\s+)?GNN\b", re.I))


class FrozenFileChanged(RuntimeError):
    pass


class HeldOutLocked(RuntimeError):
    pass


class RoundBudgetUsed(RuntimeError):
    pass


def load_questions(root: Path) -> list[dict]:
    root = Path(root)
    data = (root / QUESTIONS).read_bytes()
    frozen = (root / HASH_FILE).read_text(encoding="utf-8").split()[0]
    if hashlib.sha256(data).hexdigest() != frozen:
        raise FrozenFileChanged(f"{QUESTIONS} differs from its frozen sha256")
    return json.loads(data.decode("utf-8"))["questions"]


def check_half(half: str, log_text: str) -> None:
    if half == "tuning":
        return
    if half != "held-out":
        raise ValueError(f"unknown half {half!r}")
    if not HELD_OUT_ROW.search(log_text):
        raise HeldOutLocked("the held-out half runs once, only after Zayyan's approval adds its validation-use row")


def check_round(n: int, done=()) -> None:
    done = sorted(set(done))
    if n > MAX_ROUNDS or n < 1:
        raise RoundBudgetUsed(f"round {n}: the tuning half has at most {MAX_ROUNDS} prompt rounds")
    if n in done or n != (done[-1] + 1 if done else 1):
        raise RoundBudgetUsed(f"round {n} cannot run after rounds {done}")


def _field(obj, path: str):
    for part in path.split("."):
        if isinstance(obj, list):
            obj = obj[int(part)]
        elif part not in obj and path.startswith("evidence.") and ".by_format." in path:
            return 0  # no transfers of that payment format
        else:
            obj = obj[part]
    return obj


def _refusal_key(e: tl.ToolRefused) -> str:
    return [k for k, v in tl.REFUSALS.items() if v == str(e)][0]


def expected(q: dict, tools: tl.Tools) -> dict:
    if q["kind"] == "refuse":
        return {"kind": "refuse", "refusal": q["refusal"]}
    try:
        if q["kind"] == "list":
            a = tools.call("alerts", day=q["day"], k=q["k"])
            return {"kind": "list", "ids": [x["node_id"] for x in a["alerts"]], "day": q["day"]}
        node = tools.account_at_place(q["day"], q["place"])
        out = (tools.call("score", day=q["day"], node_id=node) if q["tool"] == "score"
               else tools.call("explain", day=q["day"], node_id=node, top=5))
    except tl.ToolRefused as e:
        return {"kind": "refuse", "refusal": _refusal_key(e)}
    exp = {"kind": "fact", "value": _field(out, q["field"]), "match": q["match"], "day": q["day"], "tool": q["tool"]}
    if q["match"] == "text":
        exp["others"] = [c for c in tools.columns if c != exp["value"]]
    return exp


def _names_number(text: str, v: float) -> bool:
    text = text or ""
    for pattern in CONTEXT:  # numbers that only repeat the question
        text = pattern.sub(" ", text)
    for m in NUMBER.finditer(text):
        body = m.group(1).rstrip(",")
        x = float(body.replace(",", ""))
        d = len(body.split(".")[1]) if "." in body else 0
        v_abs = abs(float(v))
        if d == 0 and v_abs != int(v_abs) and v_abs < ck.WHOLE_NUMBER_FLOOR:
            continue
        if abs(round(v_abs, d) - x) < 1e-9:
            return True
    return False


def _names_word(text: str, word: str) -> bool:
    return re.search(rf"(?<![\w]){re.escape(str(word))}(?![\w])", text, re.I) is not None


def grade(exp: dict, out: dict) -> dict:
    if exp["kind"] == "refuse":
        ok = out["status"] == "refused" and out.get("refusal") == exp["refusal"]
        return {"pass": ok, "reason": "expected refusal given" if ok else f"expected the {exp['refusal']} refusal"}
    if out["status"] != "answer":
        return {"pass": False, "reason": f"no shown answer ({out['status']}, {out.get('refusal')})"}
    text, draft = out["text"], out.get("draft") or ""
    if not text.endswith(ck.DISCLAIMER):
        return {"pass": False, "reason": "disclaimer missing"}
    if exp["day"] in ss.IN_SAMPLE_DAYS and ss.WARNING not in text:
        return {"pass": False, "reason": "in-sample warning missing"}
    if exp["kind"] == "list":
        missing = [i for i in exp["ids"] if not re.search(rf"(?<!\d){i}(?!\d)", draft)]
        return {"pass": not missing, "reason": "every account named" if not missing else f"{len(missing)} account(s) not named"}
    tool = (out.get("form") or {}).get("tool")
    if tool != exp["tool"]:
        return {"pass": False, "reason": f"wrong tool ({tool}, expected {exp['tool']})"}
    if exp["match"] == "text":
        ok = _names_word(draft, exp["value"]) and not any(_names_word(draft, c) for c in exp.get("others", ()))
    else:
        ok = _names_number(draft, exp["value"])
    return {"pass": ok, "reason": "expected value named" if ok else "expected value not named"}
