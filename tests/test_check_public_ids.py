"""No real account id in any tracked (public) file (Day 19, CDLA-Sharing-1.0 follow-up).

The exact check reads every account id from the local database and needs data/mulewatch.duckdb, so CI
skips it; the shape check (9-character upper-case hex words with a letter) runs everywhere.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_public_ids as cpi  # noqa: E402

DB = ROOT / "data" / "mulewatch.duckdb"
# Toy ids, checked on 2026-12-21 to be absent from the real data. Built from two halves so that this file
# never holds a whole id-shaped word (the shape check also scans this file).
A, B, C = "FFFF" + "FFFF1", "1004" + "00001", "FFFF" + "FFFF2"
IDS = {A, B, C}


def test_a_planted_id_is_found():
    assert cpi.found_ids(f"row 0: {A} sent to {B}.", IDS) == {A, B}


def test_ids_inside_longer_words_or_lower_case_are_not_ids():
    text = f"sha {A.lower()} | x{A} | {A}Z | 1{A} | {C}_1"
    assert cpi.found_ids(text, IDS) == set()


def test_a_token_that_is_not_a_real_id_is_ignored():
    assert cpi.found_ids("ACCT_A and 800000000 and 999999999", IDS) == set()


def test_hex_like_needs_a_letter_and_nine_upper_case_characters():
    assert cpi.hex_like(f"{A} {B} {A.lower()} {A[:8]} ACCT_A") == {A}


def test_tracked_files_include_notebooks_and_docs_and_skip_binaries():
    files = cpi.tracked_text_files()
    names = {p.as_posix().split("/mulewatch/")[-1] for p in files}
    assert any(n.endswith("notebooks/02_eda_hi_small.ipynb") for n in names)
    assert any(n.endswith("docs/data_dictionary.md") for n in names)
    assert not any(n.endswith((".png", ".duckdb", ".parquet")) for n in names)


def toy_db(path, table, **columns):
    import duckdb
    import pandas as pd

    con = duckdb.connect(str(path))
    con.register("f", pd.DataFrame(columns))
    con.execute(f"CREATE TABLE {table} AS SELECT * FROM f")
    con.close()
    return path


def test_an_id_of_any_dataset_is_real(tmp_path):
    """Until 2026-12-23 only HI-Small's ids were known, so a HI-Medium id in a public file would have passed."""
    small = toy_db(tmp_path / "small.duckdb", "accounts", account=[A])
    medium = toy_db(tmp_path / "medium.duckdb", "accounts", account=[B])
    assert cpi.real_among({A, B, C}, [small, medium]) == {A, B}
    assert cpi.real_among({A, B, C}, [small]) == {A}
    assert cpi.real_among(set(), [small, medium]) == set()


def test_a_missing_dataset_is_said_not_hidden(tmp_path, monkeypatch, capsys):
    small = toy_db(tmp_path / "small.duckdb", "accounts", account=[A])
    monkeypatch.setattr(cpi, "DATABASES", (small, tmp_path / "medium.duckdb"))
    monkeypatch.setattr(cpi, "tracked_text_files", lambda: [])
    assert cpi.main() == 0
    out = capsys.readouterr().out
    assert "not checked against medium.duckdb" in out and "exact check (small.duckdb)" in out


@pytest.mark.skipif(not DB.exists(), reason="needs the local database (not on CI)")
def test_no_tracked_file_holds_a_real_account_id():
    assert cpi.problems([d for d in cpi.DATABASES if d.exists()]) == []


def test_no_tracked_file_holds_a_hex_like_account_word():
    assert cpi.problems(None) == []
