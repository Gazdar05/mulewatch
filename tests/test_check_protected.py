"""The protected-files gate (scripts/check_protected.py): its pure parts."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_protected as cp  # noqa: E402


def test_unlock_entries_counts_only_entry_lines():
    header = "# Test unlock log\n\nEvery time the locked test (or stress) rows are loaded, one line is added here.\n"
    assert cp.unlock_entries(header) == 0
    assert cp.unlock_entries(header + "- 2026-12-30 test: Day 18 comparison\n") == 1


def test_the_real_unlock_log_has_no_entries():
    text = (Path(__file__).resolve().parents[1] / "docs" / "test_unlock_log.md").read_text(encoding="utf-8")
    assert cp.unlock_entries(text) == 0


def test_frozen_list_covers_the_model_split_and_budget():
    for must in ("models/tree_day9.txt", "docs/split_manifest.json", "docs/gnn_neighbour_budget.json",
                 "docs/test_unlock_log.md", "docs/graph_manifest.json"):
        assert must in cp.FROZEN
