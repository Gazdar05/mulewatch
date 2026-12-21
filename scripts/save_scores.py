"""Day 20: save the scores of the three frozen models for Sep 3-8 (src/mulewatch/score_store.py).

Reads the saved, checksum-verified features and transfers of train (Sep 3-6, plus Sep 1-2 transfers as
history) and validation (Sep 7-8). Never reads labels, and never the test or stress days.
Refuses before reading anything unless: the read is already logged in docs/validation_use_log.md, the
unlock log holds exactly its 2 approved Day 18 lines, and every model file matches its sha256.
Saves nothing unless every model's Sep 7-8 scores equal its frozen validation checksum.

Sep 3-6 scores are IN-SAMPLE (the models were fitted on those days): never a result.
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

import pandas as pd  # noqa: E402

import build_graph as bg  # noqa: E402
import check_protected  # noqa: E402
import compare_models as cm  # noqa: E402
import train_gnn as tg  # noqa: E402
import train_tree as tt  # noqa: E402
from mulewatch import features, score_store as ss  # noqa: E402

USE_LOG = ROOT / "docs" / "validation_use_log.md"
UNLOCK_LOG = ROOT / "docs" / "test_unlock_log.md"
MANIFEST = ROOT / "docs" / "score_store_manifest.json"
NAMES = {cm.GNN: "score_gnn", cm.V1: "score_tree_v1", cm.V2: "score_tree_v2"}
PARTS = ("train", "validation")  # never test or stress


def refusals(use_log: str, unlock_log: str, shas_match: bool) -> list[str]:
    found = []
    if not ss.read_is_logged(use_log):
        found.append("the Day 20 validation read is not logged in docs/validation_use_log.md yet")
    found += check_protected.unlock_log_problems(unlock_log)
    if not shas_match:
        found.append("a model file differs from its manifest sha256")
    return found


def checksum_problems(frame: pd.DataFrame, m: dict) -> list[str]:
    got = ss.model_checksums(frame, "validation")
    return [f"{name}: Sep 7-8 scores differ from the frozen validation checksum"
            for name, col in NAMES.items() if got[col] != m[name]["validation_score_checksum"]]


def main() -> int:
    m = cm.manifests()
    shas = cm.model_shas(m)
    problems = refusals(USE_LOG.read_text(encoding="utf-8"), UNLOCK_LOG.read_text(encoding="utf-8"),
                        all(shas[n] == m[n]["model_sha256"] for n in m))
    if problems:
        raise SystemExit("NOT RUN:\n- " + "\n- ".join(problems))
    tg.setup_gpu()
    rows = pd.concat([features.load_features(p, **tg.SAVED) for p in PARTS], ignore_index=True)
    edges = pd.concat([bg.read_edges(p) for p in PARTS], ignore_index=True)
    scores, filled = cm.score_models({"rows": rows, "edges": edges}, m)
    frame = ss.assemble({NAMES[n]: s for n, s in scores.items()})
    problems = checksum_problems(frame, m)
    if problems:
        raise SystemExit("NOT SAVED:\n- " + "\n- ".join(problems))
    man = ss.save(frame, ROOT / ss.STORE_FILE, MANIFEST, extra={
        "model_sha256": {NAMES[n]: shas[n] for n in m},
        "validation_checksums_match_frozen": True,
        "in_sample_checksums": ss.model_checksums(frame, "in-sample"),
        "filled_empty_values": filled, "written_on": str(date.today())} | tt.stamp())
    if check_protected.unlock_log_problems(UNLOCK_LOG.read_text(encoding="utf-8")):
        raise SystemExit("the unlock log changed during the run")
    print(json.dumps({k: man[k] for k in ("rows", "rows_per_day", "checksum")}, indent=1))
    print(ss.WARNING)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
