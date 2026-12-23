"""Investigator v2: does a router turn questions into the right requests? (docs/investigator_v2.md)

  python scripts/investigator_v2_eval.py keywords dev          free to run; every run is logged
  python scripts/investigator_v2_eval.py model dev             needs a local Ollama with granite4:3b
  python scripts/investigator_v2_eval.py final                 both routers on the held-out questions, once
At most 3 logged development rounds with different code per router. Only requests are graded; no saved score is read.
"""

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from mulewatch.investigator import v2  # noqa: E402

QUESTIONS, RES = ROOT / "docs" / "investigator_v2_questions.txt", ROOT / "docs" / "results"
LOG, FINAL = RES / "investigator_v2_rounds.csv", RES / "investigator_v2_heldout.csv"
MAX_ROUNDS = 3


def questions(first_letters: str) -> list[dict]:
    data = QUESTIONS.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != QUESTIONS.with_suffix(".sha256").read_text(encoding="utf-8").split()[0]:
        sys.exit("STOP: the frozen questions changed")
    return [q for q in v2.parse_questions(data.decode("utf-8")) if q["id"][0] in first_letters]


def router(name: str):
    if name == "keywords":
        return v2.keyword_router
    from mulewatch import gpu_guard
    from mulewatch.investigator import graph, local

    local.switch_tracing_off()
    gpu_guard.llm_check_now(model_loaded=False)
    llm = graph.OllamaLLM()
    return v2.model_router(lambda system, user, schema: llm._chat(system, user, fmt=schema))


def run(name: str, qs: list[dict]) -> pd.DataFrame:
    route = router(name)
    return pd.DataFrame([{"router": name, "id": q["id"], "want": f"refuse:{q['refusal']}" if q["refusal"] else q["want"].model_dump_json(exclude_none=True)} | v2.grade(q, route)
                         for q in qs])


def dev(name: str) -> int:
    code = hashlib.sha256((ROOT / "src" / "mulewatch" / "investigator" / "v2.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12]
    log = pd.read_csv(LOG, dtype=str) if LOG.exists() else pd.DataFrame(columns=["router", "code"])
    seen = list(log.loc[log["router"] == name, "code"])
    if code not in seen and len(seen) >= MAX_ROUNDS:
        sys.exit(f"{name}: {MAX_ROUNDS} development rounds are used")
    t = run(name, questions("D"))
    print(t.loc[~t["right"], ["id", "want", "got", "form"]].to_string(index=False), f"\n{name}: {t['right'].sum()} of {len(t)} right")
    if code not in seen:
        row = {"router": name, "round": len(seen) + 1, "code": code, "right": int(t["right"].sum()), "of": len(t), "wrong": " ".join(t.loc[~t["right"], "id"])}
        pd.concat([log, pd.DataFrame([row])], ignore_index=True).to_csv(LOG, index=False, lineterminator="\n")
    return 0


def final() -> int:
    if FINAL.exists():
        sys.exit("the held-out questions were already used")
    t = pd.concat([run(n, questions("C")) for n in ("keywords", "model")], ignore_index=True)
    t.to_csv(FINAL, index=False, lineterminator="\n")
    print(t.loc[~t["right"], ["router", "id", "want", "got"]].to_string(index=False))
    print(t.groupby("router")["right"].agg(["sum", "count"]))
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("keywords", "model", "final"))
    p.add_argument("part", nargs="?", choices=("dev",))
    a = p.parse_args()
    if (a.what == "final") == (a.part == "dev"):
        p.error("use 'keywords dev', 'model dev' or 'final'")
    sys.exit(final() if a.what == "final" else dev(a.what))
