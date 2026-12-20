"""Dry run of the Day 18 locked path, on VALIDATION only (no test or stress row is read).

Validation is treated as a locked part for this run (splits.LOCKED_PARTS patched), with the unlock log
redirected to a scratch file, so every loader must carry unlock_reason and log_path exactly as on Day 18.
Checks: one log line for validation despite many reads (compare.opened_once); edges built by
graph.part_edges (the test-day branch) equal the saved validation edges, order included; scores from
those edges equal the scores from the saved edges; the real unlock log is unchanged.
"""
import hashlib
import json
import tempfile
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

import pandas as pd  # noqa: E402
import compare_models as cm  # noqa: E402
import train_gnn as tg  # noqa: E402
import build_graph as bg  # noqa: E402
from mulewatch import compare, db, graph, splits  # noqa: E402

real_log = ROOT / "docs" / "test_unlock_log.md"
before = hashlib.sha256(real_log.read_bytes()).hexdigest()
scratch_log = Path(tempfile.gettempdir()) / "mulewatch_dryrun_unlock_log.md"
scratch_log.unlink(missing_ok=True)

splits.LOCKED_PARTS = ("test", "stress", "validation")
con = db.connect(ROOT / "data" / "mulewatch.duckdb", read_only=True)
m = cm.manifests()
fm = json.loads(Path(tg.SAVED["manifest_path"]).read_text(encoding="utf-8"))
load = {"unlock_reason": "DRY RUN on validation, not an unlock", "log_path": scratch_log}

try:
    splits.load_split("validation", **tg.FILES)
    print("FAIL: validation opened without a reason")
except splits.TestLocked:
    print("ok: locked validation refuses without a reason")

with compare.opened_once():
    data = cm.part_inputs(con, "validation", **load)
    built = graph.part_edges(con, "validation", fm["usd_rates"], **tg.FILES, **load)
lines = [x for x in scratch_log.read_text(encoding="utf-8").splitlines() if x.startswith("- ")]
print("scratch log lines:", lines)

saved = bg.read_edges("validation")
print("edges same values and order:", built.reset_index(drop=True).equals(saved.reset_index(drop=True)),
      "| same checksum:", bg.edges_checksum(built) == bg.edges_checksum(saved), len(built), len(saved))
print("edges same rows, any order:",
      built.sort_values(["t", "row_id"]).reset_index(drop=True).equals(saved.sort_values(["t", "row_id"]).reset_index(drop=True)))

scores_saved, _ = cm.score_models(data, m)
data2 = dict(data, edges=pd.concat([bg.read_edges("train"), built], ignore_index=True))
scores_built, _ = cm.score_models(data2, m)
for n in scores_saved:
    a = scores_saved[n].sort_values(["node_id", "day"]).reset_index(drop=True)
    b = scores_built[n].sort_values(["node_id", "day"]).reset_index(drop=True)
    print(f"{n}: scores identical with built edges: {a.equals(b)}")

after = hashlib.sha256(real_log.read_bytes()).hexdigest()
print("real unlock log unchanged:", before == after)
