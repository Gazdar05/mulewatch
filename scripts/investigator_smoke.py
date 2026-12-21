"""Day 29: 3 smoke questions end to end (real store, granite4:3b on 127.0.0.1). Not evaluation questions.

    python scripts/investigator_smoke.py

Refuses unless validation-use row 36 is logged. Writes docs/investigator_smoke.json with every account
id replaced (the drafts are kept, redacted, so a blocked answer can be read).
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mulewatch import service as sv  # noqa: E402
from mulewatch.investigator import graph as ig, prompts, redact as rd, tools as tl  # noqa: E402

SMOKE = ["Which accounts are in the GNN's top 2 on Sep 5?",
         "What is tree v2's place for the account at GNN place 2 on Sep 7?",
         "Who is the owner of the top account on Sep 8?"]


def main() -> int:
    log = (ROOT / "docs" / "validation_use_log.md").read_text(encoding="utf-8")
    if not re.search(r"^\| 36 \| [^|]+ \| Days 27-31, investigator", log, re.M):
        sys.exit("REFUSED: validation-use row 36 is not logged")
    store = sv.load_store(ROOT)
    inv = ig.Investigator(tl.Tools(sv.create_app(store), columns=store.columns), ig.OllamaLLM())
    rows = []
    for q in SMOKE:
        out = inv.ask(q)
        ids = rd.ids_in(out["tool_outputs"])
        rows.append({"question": q, "status": out["status"], "refusal": out["refusal"], "form": out["form"],
                     "rewrites": out["rewrites"], "problems": [rd.redact(p, ids) for p in out["problems"]],
                     "draft": rd.redact(out["draft"], ids), "shown": rd.redact(out["text"], ids)})
        print(json.dumps(rows[-1], indent=1))
    (ROOT / "docs" / "investigator_smoke.json").write_text(
        json.dumps({"prompts": prompts.VERSION, "model": ig.MODEL, "options": ig.OPTIONS, "answers": rows}, indent=1) + "\n",
        encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
