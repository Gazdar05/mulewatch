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


def names(tmp_path, *files):
    for f in files:
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text("x", encoding="utf-8")
    return tmp_path


def test_the_sealed_hi_medium_days_leave_no_trace_before_the_opening(tmp_path):
    assert cp.hi_medium_problems(names(tmp_path, "docs/results/hi_medium_setup_runs.csv", "data/hi_medium/truth_2022-09-11.parquet"), opened=False) == []
    for trace in ("docs/hi_medium_opening_log.md", "docs/results/hi_medium_test_runs.csv", "data/hi_medium/truth_2022-09-12.parquet",
                  "data/hi_medium/test/rows_2022-09-16.parquet", "data/hi_medium/scores_gnn-40-s0-2022-09-14.parquet"):
        assert len(cp.hi_medium_problems(names(tmp_path / trace.replace("/", "_"), trace), opened=False)) == 1, trace


def test_after_the_opening_its_log_and_results_are_frozen_too():
    assert cp.HI_MEDIUM_OPENED and cp.HI_MEDIUM_OPENED_AT == "610842f"
    assert set(cp.FROZEN_SINCE_HI_MEDIUM) == {"docs/hi_medium_opening_log.md", "docs/hi_medium_frozen.json", *(
        f"docs/results/hi_medium_test_{x}" for x in ("runs.csv", "ranges.csv", "differences.csv", "headline.json"))}


def test_the_sealed_hi_large_days_leave_no_trace(tmp_path):
    fine = names(tmp_path, "data/hi_large/truth_2022-09-18.parquet", "docs/hi_large_manifest.json", "docs/results/hi_large_tree.csv")
    assert cp.hi_large_problems(fine) == []
    for trace in ("docs/hi_large_opening_log.md", "docs/results/hi_large_test_runs.csv", "data/hi_large/truth_2022-09-19.parquet",
                  "data/hi_large/x/rows_2022-09-26.parquet", "data/hi_large/scores-2022-10-16.parquet", "data/hi_large/edges_2022-11-04.parquet"):
        assert len(cp.hi_large_problems(names(tmp_path / trace.replace("/", "_"), trace))) == 1, trace


def test_only_changed_or_deleted_release_1_results_are_problems():
    text = "A\tdocs/results/new.csv\nM\tdocs/results/compare_test.csv\nD\tdocs/gnn_manifest.json\nM\tdocs/TASKS.md\nR090\tdocs/results/a.csv\tdocs/results/b.csv\n"
    assert cp.changed_history(text) == ["docs/results/compare_test.csv", "docs/gnn_manifest.json", "docs/results/a.csv"]
