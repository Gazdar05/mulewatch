"""scripts/hi_large.py: stop rules of the download and the load, and one GNN seed per process."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import hi_large as hl  # noqa: E402


def test_counts_far_from_the_description_stop_and_rounding_does_not():
    good = {"transfers": 179_702_229, "accounts": 2_116_168, "laundering": 222_900}
    assert hl.off_description(good) == []
    assert hl.off_description(good | {"laundering": 230_000}) == ["laundering"]
    assert hl.off_description(good | {"transfers": 176_000_000, "accounts": 2_200_000}) == ["transfers", "accounts"]


def test_a_file_of_another_size_or_with_other_columns_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(hl, "RAW", tmp_path)
    monkeypatch.setattr(hl, "BYTES", {"HI-Large_Trans.csv": 5, "HI-Large_Patterns.txt": 3})
    (tmp_path / "HI-Large_Patterns.txt").write_bytes(b"abc")
    with pytest.raises(SystemExit, match="missing"):
        hl.check_files()
    (tmp_path / "HI-Large_Trans.csv").write_bytes(b"a,b\r\n")
    with pytest.raises(SystemExit, match="columns"):
        hl.check_files()
    (tmp_path / "HI-Large_Trans.csv").write_bytes(b"a,b\r\n1")
    with pytest.raises(SystemExit, match="bytes"):
        hl.check_files()


def test_the_download_waits_for_the_committed_rules_and_enough_disk():
    assert hl.may_download(free_gb=140, recipe_committed=True) == ""
    assert "disk" in hl.may_download(free_gb=80, recipe_committed=True)  # 17 GB + about 45 GB of work + 40 GB left over
    assert "rules" in hl.may_download(free_gb=140, recipe_committed=False)


def test_the_file_comparison_sees_values_empty_places_and_rows(tmp_path):
    from mulewatch import db

    def write(name, sql):
        db.connect(":memory:").execute(f"COPY ({sql}) TO '{(tmp_path / name).as_posix()}' (FORMAT parquet)")
        return tmp_path / name

    a = write("a", "SELECT * FROM (VALUES (1, 0.5::DOUBLE), (2, NULL)) t(node_id, x)")
    assert hl.differences(a, a) == []
    assert hl.differences(a, write("b", "SELECT * FROM (VALUES (1, 0.5000001::DOUBLE), (2, NULL)) t(node_id, x)")) == ["x"]
    assert hl.differences(a, write("c", "SELECT * FROM (VALUES (1, 0.5::DOUBLE), (2, 0.0)) t(node_id, x)")) == ["x"]
    assert hl.differences(a, write("d", "SELECT * FROM (VALUES (1, 0.5::DOUBLE)) t(node_id, x)")) == ["rows or column names"]
