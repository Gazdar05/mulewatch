"""Investigator v2: the one run on all held-out questions, 20 from outside (Z) and 60 of Claude's (C). docs/investigator_v2.md

  python scripts/investigator_v2_heldout.py check    are both question files frozen, and is the code committed? Runs no question
  python scripts/investigator_v2_heldout.py run      keyword rules and local model (granite4:3b, Ollama), once
"right" needs the exact request, or the refusal with the right reason. "refused" also shows whether a wrong refusal reason was at least a
refusal. The router is chosen by the rule written on 2026-12-23: the model only if it is better on the held-out questions, all 80 together.
"""

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import investigator_v2_eval as ev  # noqa: E402
import pandas as pd  # noqa: E402

from mulewatch.investigator import v2  # noqa: E402

OUTSIDE = ev.ROOT / "docs" / "investigator_v2_questions_outside.txt"
CODE = ("src/mulewatch/investigator", "docs/investigator_v2_questions.txt", "docs/investigator_v2_questions_outside.txt")


def frozen(path: Path) -> list[dict]:
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != path.with_suffix(".sha256").read_text(encoding="utf-8").split()[0]:
        sys.exit(f"STOP: {path.name} changed")
    return v2.parse_questions(data.decode("utf-8"))


def choose(right: dict) -> str:
    """{router: right answers on all held-out questions}. The simpler one unless the model is better."""
    return "model" if right["model"] > right["keywords"] else "keywords"


def summary(t: pd.DataFrame) -> pd.DataFrame:
    t = t.assign(group=t["id"].str[0].map({"Z": "20 from outside", "C": "60 by Claude"}))
    should = t["want"].str.startswith("refuse")
    refused = t["got"].str.startswith("refuse")
    t = t.assign(answered_but_should_refuse=should & ~refused, refused_but_should_answer=~should & refused, wrong_request=~should & ~refused & ~t["right"],
                 wrong_reason=should & refused & ~t["right"])
    return t.groupby(["router", "group"], sort=False).agg(right=("right", "sum"), of=("right", "size"), **{
        c: (c, "sum") for c in ("answered_but_should_refuse", "wrong_request", "refused_but_should_answer", "wrong_reason")}).reset_index()


def main(what: str) -> int:
    import subprocess

    qs = frozen(OUTSIDE) + [q for q in frozen(ev.QUESTIONS) if q["id"][0] == "C"]
    if subprocess.run(["git", "status", "--porcelain", "--", *CODE], cwd=ev.ROOT, capture_output=True, text=True, check=True).stdout.strip():
        sys.exit("STOP: the investigator or the questions are not committed")
    print(len(qs), "questions, frozen and committed")
    if what == "check":
        return 0
    if ev.FINAL.exists():
        sys.exit("the held-out questions were already used")
    t = pd.concat([ev.run(n, qs) for n in ("keywords", "model")], ignore_index=True)
    t.to_csv(ev.FINAL, index=False, lineterminator="\n")
    s = summary(t)
    s.to_csv(ev.RES / "investigator_v2_heldout_summary.csv", index=False, lineterminator="\n")
    print(t.loc[~t["right"], ["router", "id", "want", "got"]].to_string(index=False), s.to_string(index=False), sep="\n")
    print("used from now on:", choose(t.groupby("router")["right"].sum().to_dict()))
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("check", "run"):
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
