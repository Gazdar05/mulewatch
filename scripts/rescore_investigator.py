"""Correction of 2026-12-22: score the SAVED investigator answers again with the repaired scorer.

    python scripts/rescore_investigator.py

No language model runs and no original file is changed. Reads the three saved result files, keeps the
expected values saved with them, and writes docs/results/investigator_rescored.csv (one row per question)
and docs/results/investigator_rescored_summary.csv (one row per run, old and new pass counts).
The saved files do not hold the full shown text, so the disclaimer and in-sample warning checks are taken
from the first scoring: an answer can only go from pass to fail here.
"""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mulewatch import features  # noqa: E402
from mulewatch.investigator import checker as ck, evaluate as ev  # noqa: E402

RES = ROOT / "docs" / "results"
RUNS = {"tuning round 1": "investigator_tuning_round1.csv", "tuning round 2": "investigator_tuning_round2.csv",
        "held-out": "investigator_heldout.csv"}


def rescore(root: Path = ROOT) -> tuple[pd.DataFrame, pd.DataFrame]:
    questions = {q["id"]: q for q in ev.load_questions(root)}
    rows, runs = [], []
    for run, name in RUNS.items():
        t = pd.read_csv(root / "docs" / "results" / name, keep_default_na=False)
        for r in t.to_dict("records"):
            q, form = questions[r["id"]], json.loads(r["form"])
            old = str(r["pass"]) == "True"
            new, reason, tool_ok = old, r["reason"], None
            if q["kind"] == "fact":
                tool_ok = (form or {}).get("tool") == q["tool"]
                if old:
                    value = r["expected"] if q["match"] == "text" else float(r["expected"])
                    exp = {"kind": "fact", "value": value, "match": q["match"], "day": q["day"], "tool": q["tool"],
                           "others": [c for c in features.FEATURES if c != value]}
                    g = ev.grade(exp, {"status": r["status"], "draft": r["draft"], "form": form, "refusal": r["refusal"],
                                       "text": ck.finish(r["draft"], q["day"])})
                    new, reason = g["pass"], g["reason"]
            rows.append({"run": run, "id": r["id"], "kind": q["kind"], "published_pass": old, "corrected_pass": new,
                         "right_tool": tool_ok, "reason": reason})
        d = pd.DataFrame([x for x in rows if x["run"] == run])
        facts = d[d.kind == "fact"]
        runs.append({"run": run, "questions": len(d), "published_passed": int(d.published_pass.sum()),
                     "corrected_passed": int(d.corrected_pass.sum()), "fact_questions": len(facts),
                     "right_tool": int(facts.right_tool.sum()),
                     "changed": " ".join(d.id[d.published_pass != d.corrected_pass])})
    return pd.DataFrame(rows), pd.DataFrame(runs)


def main() -> int:
    rows, runs = rescore()
    rows.to_csv(RES / "investigator_rescored.csv", index=False, lineterminator="\n")
    runs.to_csv(RES / "investigator_rescored_summary.csv", index=False, lineterminator="\n")
    print(runs.to_string(index=False))
    print(rows[(~rows.corrected_pass) | (rows.right_tool == False)].to_string(index=False))  # noqa: E712
    return 0


if __name__ == "__main__":
    sys.exit(main())
