import pandas as pd
import pytest

from mulewatch import db, patterns

HEADER = ("Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,"
          "Amount Paid,Payment Currency,Payment Format,Is Laundering\n")
ROWS = [
    "2022/09/01 00:20,010,8000A,010,8000A,10.50,US Dollar,10.50,US Dollar,Reinvestment,0",
    "2022/09/01 00:06,021174,8007B,012,8001C,20.00,Euro,20.00,Euro,ACH,1",
    "2022/09/01 00:06,021174,8007B,012,8001C,20.00,Euro,20.00,Euro,ACH,1",  # exact duplicate
    "2022/09/02 09:00,03208,8000D,001,8000E,5.00,US Dollar,4.00,Euro,Cheque,0",
]


@pytest.fixture
def con(tmp_path):
    csv = tmp_path / "t.csv"
    csv.write_text(HEADER + "\n".join(ROWS) + "\n", encoding="utf-8")
    c = db.connect(":memory:")
    assert db.load_transactions(c, csv) == 4
    return c


def test_columns_and_types(con):
    d = db.run(con, "describe").set_index("column_name")["column_type"]
    assert list(d.index)[:6] == ["row_id", "ts", "from_bank", "from_account", "to_bank", "to_account"]
    assert d["from_bank"] == "VARCHAR" and d["ts"] == "TIMESTAMP"


def test_bank_leading_zeros_kept(con):
    banks = set(con.execute("SELECT from_bank FROM transactions").df()["from_bank"])
    assert {"010", "021174", "03208"} == banks


def test_timestamp_parsed(con):
    t = db.run(con, "timestamps").iloc[0]
    assert t["min_ts"] == pd.Timestamp("2022-09-01 00:06")
    assert t["max_ts"] == pd.Timestamp("2022-09-02 09:00")


def test_duplicates_and_labels(con):
    d = db.run(con, "duplicates").iloc[0]
    assert (d["duplicate_groups"], d["surplus_rows"]) == (1, 1)
    assert db.run(con, "label_counts").set_index("is_laundering")["n_rows"].to_dict() == {0: 2, 1: 2}


def test_file_order_not_time_sorted(con):
    assert db.run(con, "timestamps_order").iloc[0]["backwards_steps"] == 1


def test_amount_checks(con):
    a = db.run(con, "amount_checks").iloc[0]
    assert a["self_transfers"] == 1 and a["cross_ccy_rows"] == 1


def test_bad_value_fails_load(tmp_path):
    csv = tmp_path / "bad.csv"
    csv.write_text(HEADER + "not-a-date,010,A,010,A,1,US Dollar,1,US Dollar,ACH,0\n")
    with pytest.raises(Exception):
        db.load_transactions(db.connect(":memory:"), csv)


def test_parse_patterns(tmp_path):
    p = tmp_path / "p.txt"
    p.write_text("BEGIN LAUNDERING ATTEMPT - FAN-OUT:  Max 2-degree Fan-Out\nrowA\nrowB\n"
                 "END LAUNDERING ATTEMPT - FAN-OUT\n\nBEGIN LAUNDERING ATTEMPT - CYCLE:  Max 3 hops\nrowC\n"
                 "END LAUNDERING ATTEMPT - CYCLE\n")
    rows = patterns.parse_patterns(p)
    assert rows == [("FAN-OUT", "rowA"), ("FAN-OUT", "rowB"), ("CYCLE", "rowC")]
    assert patterns.summarise(rows) == {"FAN-OUT": 2, "CYCLE": 1}


def test_parse_blocks_and_endpoints(tmp_path):
    p = tmp_path / "p.txt"
    p.write_text(
        "BEGIN LAUNDERING ATTEMPT - FAN-OUT:  Max 2-degree Fan-Out\n"
        "2022/09/01 00:06,01,S1,02,R1,1,US Dollar,1,US Dollar,ACH,1\n"
        "2022/09/01 00:07,01,S1,03,R2,1,US Dollar,1,US Dollar,ACH,1\n"
        "END LAUNDERING ATTEMPT - FAN-OUT\n"
    )
    blocks = patterns.parse_blocks(p)
    assert len(blocks) == 1 and blocks[0][0] == "FAN-OUT" and len(blocks[0][1]) == 2
    assert patterns.distinct_endpoints(blocks[0][1]) == (1, 2)


def test_explore_queries_run_on_small_table(con):
    for q in ["explore_amount_by_currency", "explore_amount_by_label", "explore_format_by_label",
              "explore_currency_by_label", "explore_format_vs_selftransfer",
              "explore_bitcoin_crosstab", "explore_fx_ratio", "explore_banks",
              "explore_bank_concentration", "explore_txn_per_account", "explore_account_roles",
              "explore_account_multi_bank", "explore_hour_of_day", "explore_midnight_spike",
              "explore_midnight_by_format", "explore_top_senders", "explore_hour0_by_day"]:
        db.run(con, q)  # must execute without error
    roles = db.run(con, "explore_account_roles").iloc[0]
    assert roles["sender_only"] + roles["receiver_only"] + roles["both"] == 5  # 8000A + 4 others


def test_all_explore_sql_files_run(con):
    """Picks up every explore_*.sql, so a new query cannot be added without being run here."""
    names = sorted(f.stem for f in db.SQL_DIR.glob("explore_*.sql"))
    assert names
    for name in names:
        db.run(con, name)  # must execute; an empty result is fine on a 4-row table


def test_top_senders_and_movement(con):
    top = db.run(con, "explore_top_senders").iloc[0]
    assert (top["account"], top["n_sent"], top["distinct_receivers"]) == ("8007B", 2, 1)
    moves = db.run(con, "explore_movement_by_label").set_index("is_laundering")
    assert moves.loc[0, ["cross_bank", "cross_currency", "self_transfers"]].tolist() == [1, 1, 1]
    assert moves.loc[1, ["cross_bank", "cross_currency", "self_transfers"]].tolist() == [2, 0, 0]


def test_bank_ids_would_merge_if_numeric(tmp_path):
    csv = tmp_path / "b.csv"
    csv.write_text(HEADER + "2022/09/01 00:00,010,A,0010,B,1,Euro,1,Euro,ACH,0\n", encoding="utf-8")
    c = db.connect(":memory:")
    db.load_transactions(c, csv)
    r = db.run(c, "explore_bank_id_padding").iloc[0]
    assert (r["n_bank_ids"], r["n_if_numeric"]) == (2, 1)


def test_tag_laundering_matches_and_leaves_others_missing(con):
    blocks = [("FAN-OUT", [ROWS[1].split(",")])]
    tagged = patterns.tag_laundering(db.run(con, "laundering_rows"), patterns.to_frame(blocks))
    assert tagged["typology"].tolist() == ["FAN-OUT", "FAN-OUT"]  # both exact duplicates match
    other = [("CYCLE", [ROWS[1].replace("20.00", "21.00").split(",")])]
    tagged = patterns.tag_laundering(db.run(con, "laundering_rows"), patterns.to_frame(other))
    assert tagged["typology"].isna().all()


@pytest.mark.parametrize("text", [
    "BEGIN LAUNDERING ATTEMPT - CYCLE\nrow\n",
    "stray line\n",
    "BEGIN LAUNDERING ATTEMPT - CYCLE\nBEGIN LAUNDERING ATTEMPT - STACK\n",
])
def test_malformed_patterns_file_raises(tmp_path, text):
    p = tmp_path / "p.txt"
    p.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        patterns.parse_blocks(p)
