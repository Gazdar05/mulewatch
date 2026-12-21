"""The protected-files gate (scripts/check_protected.py): its pure parts."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_protected as cp  # noqa: E402


def test_unlock_entries_counts_only_entry_lines():
    header = "# Test unlock log\n\nEvery time the locked test (or stress) rows are loaded, one line is added here.\n"
    assert cp.unlock_entries(header) == 0
    assert cp.unlock_entries(header + "- 2026-12-30 test: Day 18 comparison\n") == 1


HEADER = "# Test unlock log\n\nEvery time the locked test (or stress) rows are loaded, one line is added here.\n\n"
REASON = "Day 18: one opening for GNN, tree v1 and tree v2, approved by Zayyan on 2026-12-21"
TEST = f"- 2026-12-21 07:58 UTC | test | {REASON} | checksum 678f983e3cb1\n"
STRESS = f"- 2026-12-21 08:08 UTC | stress | {REASON} | checksum 678f983e3cb1\n"


def test_the_real_unlock_log_holds_exactly_the_one_approved_opening():
    text = (Path(__file__).resolve().parents[1] / "docs" / "test_unlock_log.md").read_text(encoding="utf-8")
    assert cp.unlock_log_problems(text) == []


def test_the_approved_opening_passes():
    assert cp.unlock_log_problems(HEADER + TEST + STRESS) == []


def test_any_other_unlock_log_fails():
    other = STRESS.replace(REASON, "a second look")
    for bad in (HEADER, HEADER + TEST, HEADER + TEST + STRESS + TEST, HEADER + STRESS + TEST,
                HEADER + TEST + other, HEADER + TEST + STRESS.replace("| stress |", "| test |")):
        assert cp.unlock_log_problems(bad), bad


def test_frozen_list_covers_the_model_split_and_budget():
    for must in ("models/tree_day9.txt", "docs/split_manifest.json", "docs/gnn_neighbour_budget.json",
                 "docs/graph_manifest.json"):
        assert must in cp.FROZEN
    assert "docs/test_unlock_log.md" in cp.FROZEN_SINCE_OPENING
    assert cp.OPENED_AT == "6b03372"
