"""The Day 20 script's refusals (scripts/save_scores.py): pure parts only."""

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
pytest.importorskip("torch")  # compare_models imports the GNN code
import save_scores as sv  # noqa: E402
from mulewatch import score_store as ss  # noqa: E402

LOG = "| # | Date | Stage | Read | Why | Changed anything? |\n|---|---|---|---|---|---|\n"
LOGGED = LOG + "| 31 | 2026-12-21 | Day 20, saved scores | x | y | No |\n"
UNLOCK = (ROOT / "docs" / "test_unlock_log.md").read_text(encoding="utf-8")


def test_runs_only_when_logged_unlocked_twice_and_models_match():
    assert sv.refusals(LOGGED, UNLOCK, True) == []
    assert sv.refusals(LOG, UNLOCK, True)
    assert sv.refusals(LOGGED, UNLOCK, False)
    assert sv.refusals(LOGGED, UNLOCK + "- 2026-12-22 00:00 UTC | test | again | checksum x\n", True)


def test_only_train_and_validation_are_read():
    assert sv.PARTS == ("train", "validation")


def test_a_validation_score_change_blocks_saving():
    rows = [(n, pd.Timestamp("2022-09-07")) for n in (1, 2)]
    base = pd.DataFrame(rows, columns=["node_id", "day"])
    frame = ss.assemble({c: base.assign(score=[0.1 + k, 0.2 + k]) for k, c in enumerate(ss.MODELS)})
    got = ss.model_checksums(frame, "validation")
    m = {name: {"validation_score_checksum": got[col]} for name, col in sv.NAMES.items()}
    assert sv.checksum_problems(frame, m) == []
    frame.loc[0, "score_gnn"] += 1e-9
    assert len(sv.checksum_problems(frame, m)) == 1
