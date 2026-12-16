"""Tests for the Day 4 split, on a small hand-made table (cut days moved to Sep 2/3/4)."""

import json

import pandas as pd
import pytest

from mulewatch import db, labels, splits

HEADER = ("Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,"
          "Amount Paid,Payment Currency,Payment Format,Is Laundering\n")
CUTS = dict(train_end="2022-09-02", val_end="2022-09-03", test_end="2022-09-04")


def row(ts, fb, fa, tb, ta, label, amount="10.00"):
    return f"{ts},{fb},{fa},{tb},{ta},{amount},US Dollar,{amount},US Dollar,ACH,{label}"


A1 = row("2022/09/01 10:00", "01", "A", "02", "B", 1)        # attempt 1 starts on day 1 (train)
A2 = row("2022/09/01 11:00", "02", "B", "03", "C", 1)
A3 = row("2022/09/03 09:00", "03", "C", "04", "D", 1)        # attempt 1 continues on day 3 (validation)
N1 = row("2022/09/02 23:59", "01", "X", "01", "Y", 0)        # last minute of train
N2 = row("2022/09/03 00:00", "01", "X", "01", "Y", 0)        # first minute of validation
B1 = row("2022/09/04 08:00", "05", "E", "06", "F", 1)        # attempt 2 lives entirely in test
B2 = row("2022/09/04 09:00", "06", "F", "07", "G", 1)
U1 = row("2022/09/04 10:00", "08", "H", "09", "I", 1)        # unlisted laundering in test
T1 = row("2022/09/05 10:00", "05", "E", "06", "F", 1)        # sparse tail (stress)
ROWS = [A1, A2, A3, N1, N2, B1, B2, U1, T1]
PATTERNS = ("BEGIN LAUNDERING ATTEMPT - CYCLE:  Max 3 hops\n" + "\n".join([A1, A2, A3]) +
            "\nEND LAUNDERING ATTEMPT - CYCLE\nBEGIN LAUNDERING ATTEMPT - FAN-OUT:  x\n" +
            "\n".join([B1, B2]) + "\nEND LAUNDERING ATTEMPT - FAN-OUT\n")


def build(tmp_path, rows=ROWS, name="x"):
    csv = tmp_path / f"{name}.csv"
    csv.write_text(HEADER + "\n".join(rows) + "\n", encoding="utf-8")
    pat = tmp_path / f"{name}_patterns.txt"
    pat.write_text(PATTERNS, encoding="utf-8")
    con = db.connect(":memory:")
    db.load_transactions(con, csv)
    labels.build_labels(con, pat)
    splits.build_splits(con, pat, **CUTS)
    return con


@pytest.fixture
def con(tmp_path):
    return build(tmp_path)


@pytest.fixture
def saved(con, tmp_path):
    out, manifest = tmp_path / "splits", tmp_path / "manifest.json"
    splits.save_splits(con, out)
    splits.write_manifest(con, manifest)
    return out, manifest, tmp_path / "log.md"


def part_of(con, ts_text):
    return con.execute("SELECT s.part FROM split_transactions s JOIN transaction_labels t USING (row_id) "
                       "WHERE t.ts = ?", [pd.Timestamp(ts_text)]).fetchone()[0]


def test_every_transaction_in_exactly_one_part(con):
    n, d = con.execute("SELECT count(*), count(DISTINCT row_id) FROM split_transactions").fetchone()
    assert n == d == len(ROWS)
    assert set(con.execute("SELECT DISTINCT part FROM split_transactions").df()["part"]) == set(splits.PARTS)


def test_parts_are_strictly_chronological_and_never_overlap(con):
    spans = con.execute("""SELECT part, min(CAST(t.ts AS DATE)) first, max(CAST(t.ts AS DATE)) last
        FROM split_transactions s JOIN transaction_labels t USING (row_id) GROUP BY 1""").df().set_index("part")
    for early, late in zip(splits.PARTS, splits.PARTS[1:]):
        assert spans.loc[early, "last"] < spans.loc[late, "first"]


def test_midnight_boundary(con):
    assert part_of(con, "2022-09-02 23:59") == "train"
    assert part_of(con, "2022-09-03 00:00") == "validation"


def test_account_days_follow_their_day(con):
    bad = con.execute("""SELECT count(*) FROM split_account_days a JOIN split_days d ON d.day = a.day
                         WHERE a.part <> d.part""").fetchone()[0]
    assert bad == 0
    n = con.execute("SELECT count(*) FROM split_account_days").fetchone()[0]
    assert n == con.execute("SELECT count(*) FROM account_day_labels").fetchone()[0]


def test_bad_cut_order_rejected(tmp_path):
    csv = tmp_path / "x.csv"
    csv.write_text(HEADER + A1 + "\n", encoding="utf-8")
    pat = tmp_path / "p.txt"
    pat.write_text(PATTERNS, encoding="utf-8")
    con = db.connect(":memory:")
    db.load_transactions(con, csv)
    labels.build_labels(con, pat)
    with pytest.raises(ValueError):
        splits.build_splits(con, pat, train_end="2022-09-03", val_end="2022-09-03", test_end="2022-09-04")


def test_continuing_attempt_flag(con):
    def flag(bank, account, day):
        return bool(con.execute("""SELECT o.continuing FROM split_positive_overlap o
            JOIN accounts a ON a.node_id = o.node_id WHERE a.bank = ? AND a.account = ? AND o.day = ?""",
                                [bank, account, day]).fetchone()[0])
    assert flag("03", "C", "2022-09-03")          # attempt began on day 1, seen again in validation
    assert not flag("03", "C", "2022-09-01")      # same attempt, in its own first part
    assert not flag("06", "F", "2022-09-04")      # attempt starts and ends inside test
    assert not flag("08", "H", "2022-09-04")      # unlisted: no attempt, never "continuing"
    s = splits.summary(con).set_index("part")
    assert s.loc["validation", "continuing_positive_account_days"] == 2   # C and D on day 3
    assert s.loc["test", "continuing_positive_account_days"] == 0


def test_summary_counts(con):
    s = splits.summary(con).set_index("part")
    assert s["transfers"].to_dict() == {"train": 3, "validation": 2, "test": 3, "stress": 1}
    assert s["laundering_transfers"].to_dict() == {"train": 2, "validation": 1, "test": 3, "stress": 1}


def test_fingerprint_is_stable_and_detects_one_moved_row(tmp_path):
    a, b = build(tmp_path, name="a"), build(tmp_path, name="b")
    assert splits.fingerprint(a) == splits.fingerprint(b)
    before = splits.fingerprint(a)
    a.execute("UPDATE split_transactions SET part = 'test' WHERE row_id = 0")
    after = splits.fingerprint(a)
    assert after["transactions"] != before["transactions"]
    assert after["account_days"] == before["account_days"]


def test_manifest_matches_and_verify_passes(con, saved):
    out, manifest, _ = saved
    assert splits.verify(out, manifest) == json.loads(manifest.read_text())["fingerprint"]
    assert json.loads(manifest.read_text())["parts"]["test"]["transfers"] == 3


def test_verify_fails_if_a_file_is_tampered_with(con, saved):
    out, manifest, _ = saved
    con.execute("UPDATE split_transactions SET part = 'train' WHERE part = 'test'")
    db.export_parquet(con, "split_transactions", out / "split_transactions.parquet", splits.TABLES)
    with pytest.raises(splits.SplitMismatch):
        splits.verify(out, manifest)


def test_train_loads_freely_and_matches_the_table(con, saved):
    out, manifest, log = saved
    got = splits.load_split("train", out, manifest, log_path=log)
    assert sorted(got["transactions"]["row_id"]) == sorted(
        con.execute("SELECT row_id FROM split_transactions WHERE part='train'").df()["row_id"])
    assert not log.exists()


@pytest.mark.parametrize("part", ["test", "stress"])
@pytest.mark.parametrize("reason", [None, "", "   "])
def test_locked_parts_refuse_without_a_reason_and_log_nothing(saved, part, reason):
    out, manifest, log = saved
    with pytest.raises(splits.TestLocked):
        splits.load_split(part, out, manifest, unlock_reason=reason, log_path=log)
    assert not log.exists()


def test_unlock_with_reason_is_logged(saved):
    out, manifest, log = saved
    got = splits.load_split("test", out, manifest, unlock_reason="final exam, Day 18", log_path=log)
    assert len(got["transactions"]) == 3
    text = log.read_text(encoding="utf-8")
    assert "| test | final exam, Day 18 |" in text and text.count("\n- ") == 1


def test_later_part_never_contains_earlier_rows(con, saved):
    out, manifest, log = saved
    ts = con.execute("SELECT row_id, ts FROM transaction_labels").df().set_index("row_id")["ts"]
    parts = {p: splits.load_split(p, out, manifest, unlock_reason="test", log_path=log)["transactions"]["row_id"]
             for p in splits.PARTS}
    for early, late in zip(splits.PARTS, splits.PARTS[1:]):
        assert ts[parts[early]].max() < ts[parts[late]].min()
    assert sum(len(v) for v in parts.values()) == len(ROWS)


def test_unknown_part_rejected(saved):
    out, manifest, log = saved
    with pytest.raises(ValueError):
        splits.load_split("holdout", out, manifest, log_path=log)
