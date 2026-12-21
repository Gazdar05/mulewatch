"""Days 30-31: one evaluation round of the investigator.

    python scripts/investigator_eval.py --half tuning --round 1

The tuning half has at most 3 rounds, run in order (docs/results/investigator_tuning_log.csv). The
held-out half is refused unless its own validation-use row exists, which only Zayyan's approval adds.
Writes the per-question results with every account id redacted.
"""

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mulewatch import service as sv  # noqa: E402
from mulewatch.investigator import evaluate as ev, graph as ig, prompts, redact as rd, tools as tl  # noqa: E402

RES = ROOT / "docs" / "results"
LOG = RES / "investigator_tuning_log.csv"
LOG_COLUMNS = ["round", "prompts_version", "prompts_sha256", "code_commit", "uncommitted_code", "questions", "passed",
               "pass_rate", "routed", "forms_valid", "form_valid_rate", "answers", "blocked", "refused", "rewrites",
               "seconds"]


def done_rounds() -> list[int]:
    if not LOG.exists():
        return []
    return [int(r["round"]) for r in csv.DictReader(LOG.open(encoding="utf-8"))]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--half", required=True, choices=["tuning", "held-out"])
    ap.add_argument("--round", type=int)
    a = ap.parse_args(argv)
    log = (ROOT / "docs" / "validation_use_log.md").read_text(encoding="utf-8")
    if not re.search(r"^\| 36 \| [^|]+ \| Days 27-31, investigator", log, re.M):
        sys.exit("REFUSED: validation-use row 36 is not logged")
    try:
        ev.check_half(a.half, log)
        if a.half == "tuning":
            ev.check_round(a.round, done_rounds())
    except (ev.HeldOutLocked, ev.RoundBudgetUsed) as e:
        sys.exit(f"REFUSED: {e}")
    questions = [q for q in ev.load_questions(ROOT) if q["half"] == a.half]
    store = sv.load_store(ROOT)
    tools = tl.Tools(sv.create_app(store), columns=store.columns)
    inv = ig.Investigator(tools, ig.OllamaLLM())
    rows, t0 = [], time.time()
    for q in questions:
        exp = ev.expected(q, tools)
        out = inv.ask(q["question"])
        g = ev.grade(exp, out)
        ids = rd.ids_in(out["tool_outputs"]) | set(exp.get("ids", []))
        rows.append({"id": q["id"], "kind": q["kind"], "pass": g["pass"], "reason": g["reason"],
                     "expected": exp["refusal"] if exp["kind"] == "refuse" else ("[the listed accounts]" if exp["kind"] == "list" else str(exp["value"])),
                     "status": out["status"], "refusal": out["refusal"], "form": json.dumps(out["form"]),
                     "rewrites": out["rewrites"], "problems": rd.redact(" | ".join(out["problems"]), ids),
                     "draft": rd.redact(out["draft"], ids)})
        print(f"{q['id']} {'PASS' if g['pass'] else 'FAIL'} {out['status']:8s} {g['reason']} | {rows[-1]['draft']}", flush=True)
    seconds = round(time.time() - t0, 1)
    name = f"investigator_tuning_round{a.round}.csv" if a.half == "tuning" else "investigator_heldout.csv"
    with (RES / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    routed = [r for r in rows if r["form"] != "null" or r["refusal"] == "form"]  # questions that reached the model's form
    valid = [r for r in routed if r["refusal"] != "form"]
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "src", "scripts"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
    summary = {"round": a.round if a.half == "tuning" else "held-out", "prompts_version": prompts.VERSION,
               "prompts_sha256": hashlib.sha256((ROOT / "src/mulewatch/investigator/prompts.py").read_bytes()).hexdigest()[:12],
               "code_commit": commit, "uncommitted_code": dirty, "questions": len(rows),
               "passed": sum(r["pass"] for r in rows), "pass_rate": round(sum(r["pass"] for r in rows) / len(rows), 4),
               "routed": len(routed), "forms_valid": len(valid),
               "form_valid_rate": round(len(valid) / len(routed), 4) if routed else None,
               "answers": sum(r["status"] == "answer" for r in rows), "blocked": sum(r["status"] == "blocked" for r in rows),
               "refused": sum(r["status"] == "refused" for r in rows), "rewrites": sum(int(r["rewrites"]) for r in rows),
               "seconds": seconds}
    if a.half == "tuning":
        new = not LOG.exists()
        with LOG.open("a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=LOG_COLUMNS, lineterminator="\n")
            if new:
                w.writeheader()
            w.writerow(summary)
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
