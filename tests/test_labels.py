"""Tests for the Day 3 labels, on a small hand-made table (not the real data)."""

import pandas as pd
import pytest

from mulewatch import db, labels

HEADER = ("Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,"
          "Amount Paid,Payment Currency,Payment Format,Is Laundering\n")


def row(ts, fb, fa, tb, ta, label, amount="10.00"):
    return f"{ts},{fb},{fa},{tb},{ta},{amount},US Dollar,{amount},US Dollar,ACH,{label}"


R0 = row("2022/09/01 10:00", "01", "A", "02", "B", 1)       # A -> B, listed laundering
R1 = row("2022/09/01 11:00", "02", "B", "03", "C", 1)       # B -> C, listed: B passes it on
R2 = row("2022/09/01 23:59", "01", "X", "01", "Y", 0)       # normal, last minute of day 1
R3 = row("2022/09/02 00:00", "01", "X", "01", "Y", 0)       # normal, first minute of day 2
R3_DUP = R3                                                  # exact duplicate, must be kept
R4 = row("2022/09/02 09:00", "070", "H1", "05", "R", 1, "7.00")  # hub -> R, UNLISTED laundering
R5 = row("2022/09/02 10:00", "04", "Z", "04", "Z", 1, "3.00")    # laundering self-transfer, unlisted
R6 = row("2022/09/03 12:00", "01", "A", "01", "Y", 1, "5.00")    # A again on day 3, unlisted
R7 = row("2022/09/03 13:00", "02", "S1", "01", "S1", 0)     # same id S1 under two banks
R8 = row("2022/09/03 14:00", "010", "Q", "01", "Y", 0)      # leading-zero bank
ROWS = [R0, R1, R2, R3, R3_DUP, R4, R5, R6, R7, R8]

PATTERNS = (
    "BEGIN LAUNDERING ATTEMPT - CYCLE:  Max 3 hops\n"
    f"{R0}\n{R1}\n"
    "END LAUNDERING ATTEMPT - CYCLE\n"
)


def build(tmp_path, rows, name="x"):
    csv = tmp_path / f"{name}.csv"
    csv.write_text(HEADER + "\n".join(rows) + "\n", encoding="utf-8")
    pat = tmp_path / f"{name}_patterns.txt"
    pat.write_text(PATTERNS, encoding="utf-8")
    con = db.connect(":memory:")
    db.load_transactions(con, csv)
    labels.build_labels(con, pat)
    return con


@pytest.fixture
def con(tmp_path):
    return build(tmp_path, ROWS)


def node(con, bank, account):
    return int(con.execute("SELECT node_id FROM accounts WHERE bank=? AND account=?",
                           [bank, account]).fetchone()[0])


def day_row(con, bank, account, day):
    df = con.execute("SELECT * FROM account_day_labels WHERE node_id=? AND day=?",
                     [node(con, bank, account), day]).df()
    assert len(df) == 1, f"expected one row for {bank}/{account} on {day}"
    return df.iloc[0]


def test_one_row_per_account_and_day_and_one_per_transaction(con):
    d = con.execute("SELECT count(*) - count(DISTINCT (node_id, day)) FROM account_day_labels").fetchone()[0]
    assert d == 0
    t = con.execute("SELECT count(*), count(DISTINCT row_id) FROM transaction_labels").fetchone()
    assert t == (len(ROWS), len(ROWS))                       # duplicates kept


def test_same_id_under_two_banks_is_two_accounts(tmp_path):
    c = build(tmp_path, [row("2022/09/01 10:00", "01", "S1", "02", "S1", 0)])
    assert c.execute("SELECT count(*) FROM accounts").fetchone()[0] == 2


def test_leading_zeros_survive_parquet(con, tmp_path):
    labels.save_labels(con, tmp_path / "out")
    back = db.connect(":memory:").execute(
        f"SELECT bank FROM read_parquet('{(tmp_path / 'out' / 'accounts.parquet').as_posix()}')").df()
    assert {"010", "070", "01"} <= set(back["bank"])


def test_roles_and_label(con):
    a = day_row(con, "01", "A", "2022-09-01")      # sent laundering only
    assert (a["label"], a["sent_laundering"], a["received_laundering"]) == (1, 1, 0)
    c = day_row(con, "03", "C", "2022-09-01")      # received laundering only
    assert (c["label"], c["sent_laundering"], c["received_laundering"]) == (1, 0, 1)
    x = day_row(con, "01", "X", "2022-09-01")      # normal
    assert (x["label"], x["sent_laundering"], x["received_laundering"]) == (0, 0, 0)


def test_pass_through_needs_receive_then_send(con):
    b = day_row(con, "02", "B", "2022-09-01")
    assert (b["sent_laundering"], b["received_laundering"], b["pass_through"]) == (1, 1, 1)
    assert day_row(con, "01", "A", "2022-09-01")["pass_through"] == 0


def test_midnight_boundary_splits_days(con):
    assert day_row(con, "01", "X", "2022-09-01")["label"] == 0
    assert day_row(con, "01", "X", "2022-09-02")["label"] == 0
    # X is active on both days: two rows, not one
    n = con.execute("SELECT count(*) FROM account_day_labels WHERE node_id=?",
                    [node(con, "01", "X")]).fetchone()[0]
    assert n == 2


def test_later_laundering_does_not_turn_earlier_day_positive(con):
    # A launders on day 1 and day 3 but is not active on day 2: no day-2 row at all.
    days = con.execute("SELECT day, label FROM account_day_labels WHERE node_id=? ORDER BY day",
                       [node(con, "01", "A")]).fetchall()
    assert [(str(d), l) for d, l in days] == [("2022-09-01", 1), ("2022-09-03", 1)]
    # Y is touched by laundering on day 3 only; its day-2 row stays 0.
    assert day_row(con, "01", "Y", "2022-09-02")["label"] == 0
    assert day_row(con, "01", "Y", "2022-09-03")["label"] == 1


def test_self_transfer_counts_once_and_is_not_pass_through(con):
    z = day_row(con, "04", "Z", "2022-09-02")
    assert (z["label"], z["sent_laundering"], z["received_laundering"], z["pass_through"]) == (1, 1, 1, 0)


def test_typology_listed_and_unlisted(con):
    t = con.execute("SELECT row_id, typology FROM transaction_labels ORDER BY row_id").fetchall()
    typ = dict(t)
    assert typ[0] == "CYCLE" and typ[1] == "CYCLE"
    assert typ[5] == "UNLISTED" and typ[6] == "UNLISTED" and typ[7] == "UNLISTED"   # still label 1
    assert typ[2] is None                                                          # normal row
    assert con.execute("SELECT min(label) FROM transaction_labels WHERE typology='UNLISTED'").fetchone()[0] == 1


def test_touches_columns(con):
    a1 = day_row(con, "01", "A", "2022-09-01")
    a3 = day_row(con, "01", "A", "2022-09-03")
    assert (a1["touches_listed"], a1["touches_unlisted"]) == (1, 0)
    assert (a3["touches_listed"], a3["touches_unlisted"]) == (0, 1)


def test_hub_tag_and_only_via_hub(con):
    assert bool(con.execute("SELECT is_hub FROM accounts WHERE account='H1'").fetchone()[0])
    assert not bool(con.execute("SELECT is_hub FROM accounts WHERE account='A'").fetchone()[0])
    r = day_row(con, "05", "R", "2022-09-02")
    assert (r["label"], r["only_via_hub"]) == (1, 1)
    assert day_row(con, "03", "C", "2022-09-01")["only_via_hub"] == 0
    assert day_row(con, "070", "H1", "2022-09-02")["only_via_hub"] == 0   # the hub itself sent


def test_leakage_deleting_later_rows_changes_nothing_earlier(tmp_path):
    full = build(tmp_path, ROWS, "full")
    cut_day = "2022-09-02"
    kept = [r for r in ROWS if r.split(",")[0] <= "2022/09/02 23:59"]
    part = build(tmp_path, kept, "part")

    q_days = "SELECT * FROM account_day_labels WHERE day <= DATE '{d}' ORDER BY node_id, day"
    pd.testing.assert_frame_equal(full.execute(q_days.format(d=cut_day)).df(),
                                  part.execute(q_days.format(d=cut_day)).df())
    q_tx = "SELECT * FROM transaction_labels WHERE ts < TIMESTAMP '2022-09-03' ORDER BY row_id"
    pd.testing.assert_frame_equal(full.execute(q_tx).df(), part.execute(q_tx).df())
    # node ids of accounts seen up to the cut-off are identical (numbering is by first appearance)
    n = part.execute("SELECT count(*) FROM accounts").fetchone()[0]
    pd.testing.assert_frame_equal(
        full.execute(f"SELECT * FROM accounts WHERE node_id < {n} ORDER BY node_id").df(),
        part.execute("SELECT * FROM accounts ORDER BY node_id").df())


def test_export_rejects_unknown_table(con, tmp_path):
    with pytest.raises(ValueError):
        db.export_parquet(con, "transactions", tmp_path / "t.parquet", labels.TABLES)
