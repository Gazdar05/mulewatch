"""Tests for the four Day 8 features (network shape), on a hand-made table.

Cut days Sep 2/3/4: train = Sep 1-2, validation = Sep 3. WIDE makes Sep 1-4 all train, so Sep 4 can be
scored with its own window (Sep 2-4). Every expected value is worked out by hand in the comments.
All accounts are in bank 01 (bank size is not under test); every transfer is 10 dollars.
Window for day D: whole days D-2, D-1 and D, never later than the end of D. Every step of a path
must come in a strictly later minute than the one before it.
"""

import pandas as pd
import pytest

from mulewatch import features
from test_features import Built, check

NAN = float("nan")
WIDE = dict(train_end="2022-09-04", val_end="2022-09-05", test_end="2022-09-06")


def tx(ts, a, b):
    return f"2022/09/{ts},01,{a},01,{b},10,US Dollar,10,US Dollar,ACH,0"


ROWS = [
    # --- fan-in: A hears from P1 (Sep 1 and 3), P2 (Sep 2), P3 (Sep 3) = 3 senders in 3 days ---
    tx("01 10:00", "P1", "A"), tx("02 10:00", "P2", "A"),
    tx("03 09:00", "P1", "A"), tx("03 10:00", "P3", "A"), tx("03 12:00", "A", "Q"), tx("03 13:00", "A", "A"),
    tx("04 10:00", "P4", "A"),                                   # the next day: must not reach A on Sep 3
    tx("01 10:00", "R1", "O"), tx("04 10:00", "O", "R2"),        # a receipt from 3 days back is out of the window
    # --- two-way partners ---
    tx("01 10:00", "T", "U"), tx("03 10:00", "U", "T"), tx("03 14:00", "T", "U"),   # U: sent and received, in two days
    tx("03 09:00", "W2", "T"), tx("03 11:00", "T", "W2"), tx("03 12:00", "T", "V"),  # W2 both ways, V only received
    tx("01 10:00", "T2", "U2"), tx("04 10:00", "U2", "T2"),     # the first half is 3 days back by Sep 4
    tx("03 09:00", "TX", "TY"), tx("04 10:00", "TY", "TX"),     # the second half comes on Sep 4
    # --- shared middles: Z sends to the middles, the middles send to the end E ---
    tx("03 09:00", "Z", "B1"), tx("03 09:05", "Z", "B2"), tx("03 10:00", "B1", "E1"), tx("03 10:30", "B2", "E1"),
    tx("03 08:00", "Y", "B1"),                                   # a second far account with one middle
    tx("03 09:10", "Z", "BZ"), tx("04 11:00", "BZ", "E1"),       # a third middle, but it only pays E1 on Sep 4
    tx("03 09:00", "Z", "BA"), tx("03 09:30", "BA", "E2"), tx("03 11:00", "Z", "BB"), tx("03 10:45", "BB", "E2"),
    tx("03 12:00", "Z", "BC"), tx("03 12:00", "BC", "E3"), tx("03 11:00", "Z", "BD"), tx("03 12:00", "BD", "E3"),
    tx("03 09:00", "E4", "B5"), tx("03 10:00", "B5", "E4"),
    tx("03 09:00", "Z1", "BM"), tx("03 10:00", "BM", "E5"), tx("03 09:00", "Z2", "BN"), tx("03 10:00", "BN", "E5"),
    tx("01 09:00", "Z", "BP"), tx("03 09:00", "Z", "BQ"), tx("03 10:00", "BP", "E6"), tx("03 10:30", "BQ", "E6"),
    tx("01 09:00", "Z", "BS"), tx("04 10:00", "BS", "E7"),
    # --- three-step cycles ---
    tx("03 10:00", "CA", "CB"), tx("03 10:30", "CB", "CC"), tx("03 11:00", "CC", "CA"),
    tx("03 10:05", "CA", "CB"),                                  # the same edge again: still one (B, C) pair
    tx("03 12:00", "CA", "CD"), tx("03 12:30", "CD", "CE"), tx("03 13:00", "CE", "CA"),
    tx("03 14:00", "CF", "CG"), tx("03 14:00", "CG", "CH"), tx("03 14:30", "CH", "CF"),   # step 2 in the same minute
    tx("01 10:00", "CI", "CJ"), tx("02 10:00", "CJ", "CK"), tx("03 10:00", "CK", "CI"),   # across three days
    tx("03 10:00", "CP", "CQ"), tx("03 09:00", "CQ", "CR"), tx("03 11:00", "CR", "CP"),   # step 2 before step 1
    tx("03 10:00", "CS", "CT"), tx("03 11:00", "CT", "CS"),                               # a round trip, not a triangle
    tx("01 11:00", "CL", "CM"), tx("03 10:00", "CM", "CN"), tx("04 10:00", "CN", "CL"),   # starts 3 days before Sep 4
    tx("03 10:00", "CW", "CX"), tx("03 11:00", "CX", "CY"), tx("04 10:00", "CY", "CW"),   # closes on Sep 4
]


@pytest.fixture(scope="module")
def b(tmp_path_factory):
    return Built(tmp_path_factory.mktemp("net"), ROWS)


@pytest.fixture(scope="module")
def wide(tmp_path_factory):
    return Built(tmp_path_factory.mktemp("netwide"), ROWS, "wide", WIDE)


NEW = ("in_partners_3d", "two_way_partners_3d", "max_shared_middles_in", "cycles3_3d")


def test_the_four_new_columns_come_after_the_thirty_six_from_days_6_and_7():
    assert features.FEATURES[36:] == NEW and len(features.FEATURES) == 40
    assert features.DAY7_FEATURES == features.FEATURES[:36]


# --- fan-in over 3 days ---

def test_fan_in_counts_distinct_senders_over_three_days(b):
    check(b.account("A"), in_partners_3d=3, in_partners=2)  # P1 (twice), P2, P3; today only P1 and P3; A to A is not a partner
    check(b.account("T"), in_partners_3d=2)                  # U and W2
    check(b.account("Q"), in_partners_3d=1)


def test_an_account_that_only_sends_has_a_true_zero_not_an_empty_value(b):
    check(b.account("P1"), in_partners_3d=0, two_way_partners_3d=0, max_shared_middles_in=0, cycles3_3d=0)


def test_a_receipt_from_three_days_back_is_out_of_the_window(wide):
    check(wide.account("O", "train", "2022-09-04"), in_partners_3d=0)  # R1 paid O on Sep 1; Sep 4 sees Sep 2-4


# --- two-way partners ---

@pytest.mark.parametrize("who, expect", [
    ("T", 2),    # U (T to U on Sep 1 and 3, U to T on Sep 3) and W2; V only received. Repeats count once
    ("U", 1), ("W2", 1), ("V", 0), ("A", 0),
])
def test_two_way_partners_by_hand(b, who, expect):
    check(b.account(who), two_way_partners_3d=expect)


def test_two_way_needs_both_halves_inside_the_window(wide):
    check(wide.account("U2", "train", "2022-09-04"), two_way_partners_3d=0)  # T2 paid U2 on Sep 1, three days back
    check(wide.account("T2", "train", "2022-09-04"), two_way_partners_3d=0, in_partners_3d=1)


def test_two_way_never_uses_a_half_from_the_next_day(wide):
    for who in ("TX", "TY"):  # TX pays TY on Sep 3, TY pays TX back on Sep 4
        check(wide.account(who, "train", "2022-09-03"), two_way_partners_3d=0)
        check(wide.account(who, "train", "2022-09-04"), two_way_partners_3d=1)


# --- shared middles ---

@pytest.mark.parametrize("who, expect, why", [
    ("E1", 2, "Z reaches E1 through B1 and B2 (Z earlier each time); Y only through B1; BZ pays E1 only on Sep 4"),
    ("E2", 1, "BA counts; BB receives from Z at 11:00, after paying E2 at 10:45"),
    ("E3", 1, "BC receives and pays in the same minute: no; BD counts"),
    ("E4", 0, "the only far account is E4 itself"),
    ("E5", 1, "two middles, but from two different far accounts"),
    ("E6", 2, "BP was paid on Sep 1 and BQ on Sep 3: three days is the window"),
])
def test_shared_middles_by_hand(b, who, expect, why):
    check(b.account(who), max_shared_middles_in=expect)


def test_shared_middles_never_use_a_first_step_from_four_days_back(wide):
    check(wide.account("E7", "train", "2022-09-04"), max_shared_middles_in=0)  # Z paid BS on Sep 1; Sep 4 sees Sep 2-4


def test_a_step_on_the_next_day_appears_only_on_that_day(wide):
    check(wide.account("E1", "train", "2022-09-03"), max_shared_middles_in=2)
    check(wide.account("E1", "train", "2022-09-04"), max_shared_middles_in=3)  # B1, B2 and BZ, all paid by Z on Sep 3


# --- three-step cycles ---

@pytest.mark.parametrize("who, expect, why", [
    ("CA", 2, "(CB, CC) and (CD, CE); the repeated CA to CB edge does not add a third"),
    ("CB", 0, "CB's own triangle would need CA to pay CB after 11:00"),
    ("CC", 0, "likewise"), ("CD", 0, "likewise"),
    ("CF", 0, "the second step is in the same minute as the first"),
    ("CI", 1, "Sep 1, Sep 2, Sep 3: all inside the window of Sep 3"),
    ("CP", 0, "CQ pays CR at 09:00, before CP pays CQ at 10:00"),
    ("CS", 0, "a round trip A to B to A is not a triangle"),
    ("CW", 0, "the closing step comes on Sep 4"),
])
def test_cycles_by_hand(b, who, expect, why):
    check(b.account(who), cycles3_3d=expect)


def test_a_cycle_never_starts_four_days_back_and_closes_the_next_day(wide):
    check(wide.account("CL", "train", "2022-09-04"), cycles3_3d=0)  # CL paid CM on Sep 1, three days back
    check(wide.account("CW", "train", "2022-09-03"), cycles3_3d=0)
    check(wide.account("CW", "train", "2022-09-04"), cycles3_3d=1)


# --- empty when the history is incomplete ---

def test_days_without_two_days_before_have_empty_network_shape(b):
    a = b.account("A", "train", "2022-09-02")  # P2 paid A on Sep 2; Sep 1 and 2 lack a full window
    check(a, in_partners_3d=NAN, two_way_partners_3d=NAN, max_shared_middles_in=NAN, cycles3_3d=NAN)


# --- nothing from the future ---

def test_a_day_does_not_see_the_next_day_for_the_new_columns(tmp_path):
    full = Built(tmp_path, ROWS, "full", WIDE).features("train")
    cut = Built(tmp_path, [r for r in ROWS if not r.startswith("2022/09/04")], "cut", WIDE).features("train")
    sep3 = [f[f["day"] <= "2022-09-03"].reset_index(drop=True) for f in (full, cut)]
    assert (full["day"] == "2022-09-04").any() and sep3[0]["in_partners_3d"].max() == 3
    assert sep3[0]["two_way_partners_3d"].max() == 2 and sep3[0]["cycles3_3d"].max() == 2 and sep3[0]["max_shared_middles_in"].max() == 2
    pd.testing.assert_frame_equal(*sep3)


def test_deleting_later_rows_changes_no_earlier_network_value(b, tmp_path):
    cut = Built(tmp_path, [r for r in ROWS if not r.startswith("2022/09/04")], "cutdef")
    for part in ("train", "validation"):
        pd.testing.assert_frame_equal(b.features(part), cut.features(part))


# --- fingerprints and saving ---

def test_the_thirty_six_old_columns_have_their_own_fingerprint_that_new_columns_cannot_change(b):
    f = b.features()
    changed = f.assign(in_partners_3d=f["in_partners_3d"] + 1, cycles3_3d=9.0)
    assert features._checksum(f, features.DAY7_FEATURES) == features._checksum(changed, features.DAY7_FEATURES)
    assert features._checksum(f, features.DAY6_FEATURES) == features._checksum(changed, features.DAY6_FEATURES)
    assert features._checksum(f) != features._checksum(changed)
    cols, cols2 = features.column_checksums(f), features.column_checksums(changed)
    assert cols["best_match_3d"] == cols2["best_match_3d"] and cols["cycles3_3d"] != cols2["cycles3_3d"]


def test_the_manifest_records_the_day_7_fingerprint(b):
    import json
    b.save()
    m = json.loads(b.manifest.read_text(encoding="utf-8"))
    assert m["parts"]["validation"]["day7_checksum"] == features._checksum(b.features(), features.DAY7_FEATURES)
    assert m["parts"]["train"]["day6_checksum"] == features._checksum(b.features("train"), features.DAY6_FEATURES)
