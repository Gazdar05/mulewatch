"""Tests for the six Day 7 features (matched amounts, bursts, bank size), on a hand-made table.

Cut days Sep 2/3/4: train = Sep 1-2, validation = Sep 3. Every expected value is worked out by
hand in the comments. Banks: one letter = one bank, X* are 10 accounts of bank 09, Z* are 9 + 1
accounts of bank 11.
"""

import numpy as np
import pandas as pd
import pytest

from mulewatch import features
from test_features import Built, check

BANKS = {"A": "01", "B": "02", "C": "03", "D": "04", "E": "05", "F": "06", "G": "07", "H": "08",
         "J": "21", "K": "10", "L": "14", "M": "12", "N": "22", "P": "16", "Q": "23", "R": "15",
         "S": "13", "U": "20", "V": "17", "W": "19", "Y": "18"}
NAN = float("nan")
WIDE = dict(train_end="2022-09-04", val_end="2022-09-05", test_end="2022-09-06")  # Sep 1-4 are all train


def bank(name):
    return {"X": "09", "Z": "11"}.get(name[0]) or BANKS[name]


def tx(ts, a, b, usd, fmt="ACH"):
    return f"2022/09/{ts},{bank(a)},{a},{bank(b)},{b},{usd},US Dollar,{usd},US Dollar,{fmt},0"


ROWS = [
    # --- Sep 1-2: train; also the counting window for bank sizes ---
    tx("01 10:00", "A", "B", 100), tx("02 10:00", "B", "A", 50),
    tx("01 11:00", "A", "W", 100), tx("01 11:30", "A", "U", 100),
    *[tx(f"01 12:{i:02d}", "A", f"X{i}", 10) for i in range(10)],   # bank 09 has exactly 10 accounts
    *[tx(f"01 13:{i:02d}", "A", f"Z{i}", 10) for i in range(9)],    # bank 11 has 9 accounts here
    tx("02 08:00", "D", "J", 60), tx("02 09:00", "J", "C", 30),
    # --- Sep 3: validation ---
    tx("03 09:00", "B", "A", 200), tx("03 10:00", "A", "C", 30), tx("03 11:00", "A", "D", 150),
    tx("03 12:00", "A", "A", 7, "Wire"), tx("03 10:30", "C", "D", 12),
    tx("03 14:00", "E", "F", 40), tx("03 14:00", "F", "G", 40), tx("03 14:01", "F", "G", 10),
    tx("03 14:59", "G", "H", 5), tx("03 15:00", "G", "H", 5),
    tx("03 08:00", "V", "W", 10), tx("03 09:00", "W", "Y", 100),
    tx("03 09:00", "S", "S", 5), tx("03 10:00", "S", "S", 5),
    tx("03 15:00", "K", "L", 8), tx("03 16:00", "Z9", "Z8", 3), tx("03 17:00", "X0", "X1", 2),
    tx("03 16:00", "R", "P", 100), tx("03 23:50", "M", "N", 5),
    # --- Sep 4: test (visible here only through the WIDE cut days) ---
    tx("04 08:00", "P", "Q", 100), tx("04 09:00", "U", "Y", 100), tx("04 00:10", "N", "M", 5),
]


@pytest.fixture(scope="module")
def b(tmp_path_factory):
    return Built(tmp_path_factory.mktemp("speed"), ROWS)


@pytest.fixture(scope="module")
def wide(tmp_path_factory):
    return Built(tmp_path_factory.mktemp("wide"), ROWS, "wide", WIDE)


NEW = ("best_match_today", "best_match_3d", "match_gap_minutes", "max_in_60min", "median_gap_minutes", "bank_size_bin")


def test_the_six_new_columns_come_after_the_thirty_from_day_6():
    assert features.FEATURES[30:36] == NEW and features.DAY7_FEATURES[30:] == NEW


# --- matched amounts ---

def test_a_send_matches_the_best_earlier_receipt(b):
    # A: 200 in at 09:00, out 30 at 10:00 (0.15) and 150 at 11:00 (0.75); 50 in on Sep 2 only gives 0.6 / 0.333
    check(b.account("A"), best_match_today=0.75, best_match_3d=0.75, match_gap_minutes=120)


def test_a_smaller_receipt_against_a_larger_send_is_still_smaller_over_larger(b):
    check(b.account("B"), best_match_3d=0.5)  # 100 in on Sep 1, 200 out on Sep 3


def test_without_a_receipt_before_the_send_today_the_match_is_empty_not_zero(b):
    check(b.account("B"), best_match_today=NAN, match_gap_minutes=2820)  # Sep 1 10:00 to Sep 3 09:00 = 47 hours


def test_the_three_day_match_can_beat_the_same_day_match(b):
    # W: 100 in on Sep 1, 10 in at 08:00, 100 out at 09:00 on Sep 3
    check(b.account("W"), best_match_today=0.1, best_match_3d=1.0, match_gap_minutes=2760)


def test_a_receipt_and_a_send_in_the_same_minute_never_match(b):
    # F: 40 in and 40 out at 14:00 do not count; the 10 out at 14:01 does: 10 / 40, one minute later
    check(b.account("F"), best_match_today=0.25, best_match_3d=0.25, match_gap_minutes=1)


def test_equal_best_matches_take_the_shortest_gap(b):
    # G: 10 in at 14:01 against 5 out at 14:59 and at 15:00 both give 0.5; the gap is 58, not 59
    check(b.account("G"), best_match_today=0.5, match_gap_minutes=58)


def test_equal_best_matches_across_days_take_the_shortest_gap(b):
    # C: 30 in on Sep 2 and 30 in on Sep 3 both give 12 / 30 = 0.4; Sep 3 is 30 minutes earlier
    check(b.account("C"), best_match_today=0.4, best_match_3d=0.4, match_gap_minutes=30)


@pytest.mark.parametrize("who", ["D", "S", "K", "L"])
def test_no_pair_means_empty(b, who):
    check(b.account(who), best_match_today=NAN, best_match_3d=NAN, match_gap_minutes=NAN)  # D only received; S paid itself


def test_a_self_transfer_is_not_a_receipt_or_a_send(b):
    check(b.account("S"), best_match_today=NAN, max_in_60min=0, median_gap_minutes=NAN)


def test_days_without_two_days_before_have_no_three_day_match(b):
    j = b.account("J", "train", "2022-09-02")  # 60 in at 08:00, 30 out at 09:00
    check(j, best_match_today=0.5, best_match_3d=NAN, match_gap_minutes=NAN)


def test_receipts_older_than_two_days_do_not_count(wide):
    u = wide.account("U", "train", "2022-09-04")  # 100 in on Sep 1 is three days back
    check(u, best_match_today=NAN, best_match_3d=NAN)


def test_a_send_never_sees_a_receipt_from_a_later_day(wide, b):
    p3 = b.account("P")  # 100 in on Sep 3 at 16:00; the 100 out comes on Sep 4
    check(p3, best_match_today=NAN, best_match_3d=NAN, match_gap_minutes=NAN)
    check(wide.account("P", "train", "2022-09-04"), best_match_today=NAN, best_match_3d=1.0, match_gap_minutes=960)
    check(wide.account("N", "train", "2022-09-04"), best_match_3d=1.0, match_gap_minutes=20)  # across midnight


# --- bursts ---

@pytest.mark.parametrize("who, burst, median", [
    ("A", 1, 60),      # 09:00, 10:00, 11:00: an hour apart, so never two inside one 60-minute window
    ("B", 1, NAN),     # one transfer: no gap
    ("C", 2, 30),      # 10:00 and 10:30
    ("D", 2, 30),      # 10:30 and 11:00
    ("F", 3, 0.5),     # 14:00, 14:00, 14:01: gaps 0 and 1; ties count as separate transfers
    ("G", 3, 1),       # 14:00, 14:01, 14:59, 15:00: 14:00 to 14:59 is inside one window; gaps 1, 58, 1
    ("H", 2, 1),       # 14:59 and 15:00
    ("K", 1, NAN),
])
def test_burst_and_median_gap_by_hand(b, who, burst, median):
    check(b.account(who), max_in_60min=burst, median_gap_minutes=median)


def test_a_burst_never_reaches_into_another_day(wide):
    m3, m4 = (wide.account("M", "train", d) for d in ("2022-09-03", "2022-09-04"))
    check(m3, max_in_60min=1, median_gap_minutes=NAN)   # 23:50
    check(m4, max_in_60min=1, median_gap_minutes=NAN)   # 00:10, twenty minutes later but another day


# --- bank size ---

@pytest.mark.parametrize("who, expect", [
    ("A", 1), ("B", 1), ("C", 1), ("D", 1), ("W", 1),   # one account each in the counting window
    ("X0", 2), ("X1", 2),                               # exactly 10 accounts: the first of the 10-99 bin
    ("Z8", 1), ("Z9", 1),                               # 9 accounts in the window; Z9 first appears on Sep 3
    ("S", NAN), ("K", NAN), ("E", NAN), ("H", NAN),     # banks never seen on Sep 1-2: empty, never 0
])
def test_bank_size_bin_by_hand(b, who, expect):
    check(b.account(who), bank_size_bin=expect)


def test_bank_sizes_ignore_later_training_days(wide):
    # in WIDE the training days run to Sep 4, and Z9 (bank 11) first appears on Sep 3: still 9 accounts
    sizes = wide.banks.set_index("bank")
    assert sizes.loc["11", "accounts"] == 9 and sizes.loc["09", "accounts"] == 10
    assert "13" not in sizes.index and "05" not in sizes.index
    check(wide.account("Z9", "train", "2022-09-03"), bank_size_bin=1)


def test_bank_sizes_count_sep_1_and_2_only_and_come_from_train(tmp_path):
    b = Built(tmp_path, ROWS, "own")  # a private copy: this test edits the database
    sizes = b.banks.set_index("bank")
    assert sizes.loc["09", "accounts"] == 10 and sizes.loc["11", "accounts"] == 9
    assert "13" not in sizes.index and "05" not in sizes.index
    b.con.execute("UPDATE transactions SET amount_paid = amount_paid * 7 WHERE ts >= '2022-09-03'")
    b.con.execute("DELETE FROM transactions WHERE ts >= '2022-09-04'")
    pd.testing.assert_frame_equal(features.fit_bank_sizes(b.con, **b.files), b.banks)


@pytest.mark.parametrize("accounts, size_bin", [(1, 1), (9, 1), (10, 2), (99, 2), (100, 3), (999, 3), (1000, 4), (30000, 4)])
def test_size_bin_edges(accounts, size_bin):
    assert features.size_bin(accounts) == size_bin


# --- nothing from the future ---

def test_a_day_does_not_see_the_next_day_for_the_new_columns(tmp_path):
    full = Built(tmp_path, ROWS, "full", WIDE).features("train")
    cut = Built(tmp_path, [r for r in ROWS if not r.startswith("2022/09/04")], "cut", WIDE).features("train")
    sep3 = [f[f["day"] <= "2022-09-03"].reset_index(drop=True) for f in (full, cut)]
    assert sep3[0]["best_match_3d"].notna().sum() > 4 and (full["day"] == "2022-09-04").any()
    pd.testing.assert_frame_equal(*sep3)


def test_the_planted_bug_that_peeks_at_the_next_day_would_be_seen(b):
    # P is the case that shows it: a send on Sep 4 matching a receipt on Sep 3 must not appear on Sep 3
    assert np.isnan(b.account("P")["best_match_3d"])


# --- fingerprints and saving ---

def test_day_6_columns_have_their_own_fingerprint_that_new_columns_cannot_change(b):
    f = b.features()
    changed = f.assign(best_match_3d=f["best_match_3d"].fillna(0) + 1, bank_size_bin=9.0)
    assert features._checksum(f, features.DAY6_FEATURES) == features._checksum(changed, features.DAY6_FEATURES)
    assert features._checksum(f) != features._checksum(changed)
    cols = features.column_checksums(f)
    assert list(cols) == list(features.FEATURES) and cols["out_count"] == features.column_checksums(changed)["out_count"]
    assert cols["best_match_3d"] != features.column_checksums(changed)["best_match_3d"]


def test_the_manifest_records_bank_sizes_as_a_counting_window_and_the_day_6_fingerprint(b):
    import json
    where = b.save()
    m = json.loads(b.manifest.read_text(encoding="utf-8"))
    assert "counting window, not training rows" in m["bank_sizes"]["counted_on"]
    assert m["bank_sizes"]["bin_edges"] == [10, 100, 1000] and m["bank_sizes"]["banks"] == len(b.banks)
    assert m["parts"]["validation"]["day6_checksum"] == features._checksum(b.features(), features.DAY6_FEATURES)
    pd.testing.assert_frame_equal(features.load_bank_sizes(**where), b.banks)


def test_changed_bank_sizes_are_refused(b):
    from mulewatch import db
    where = b.save()
    bad = b.banks.assign(size_bin=4)
    b.con.register("changed_banks", bad)
    db.export_parquet(b.con, "changed_banks", b.dir / "bank_sizes.parquet", ("changed_banks",))
    with pytest.raises(features.FeatureMismatch):
        features.load_bank_sizes(**where)


# --- the report table ---

def test_score_table_gives_all_no_hubs_listed_and_unlisted_views():
    rng = np.random.default_rng(1)
    n = 4000
    data = pd.DataFrame({"label": 0, "is_hub": False, "listed": False, "x": rng.random(n)})
    data.loc[:39, "label"] = 1
    data.loc[:19, "listed"] = True      # 20 listed positives
    data.loc[:4, "is_hub"] = True       # 5 of them are hubs
    data["x"] = data["x"] + 5 * (data.index < 20)  # listed positives score high, unlisted ones are noise
    t = features.score_table(data, ["x"]).set_index("view")
    assert list(t.index) == ["all", "no hubs", "listed", "unlisted"]
    assert t["positives"].to_dict() == {"all": 40, "no hubs": 35, "listed": 15, "unlisted": 20}
    assert t.loc["listed", "high_first"] == pytest.approx(1.0) and t.loc["unlisted", "high_first"] < 0.05
