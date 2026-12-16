"""Tests for the Day 6 features, on a small hand-made table (cut days Sep 2/3/4).

A is the interesting account. Validation is Sep 3, so its 2 days before are Sep 1 and 2.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mulewatch import db, features, labels, splits
from test_splits import build

BANK = dict(A="01", B="02", C="03", D="04", E="05")


def tx(ts, a, b, paid, fmt, label=0, cur="US Dollar", got=None, got_cur=None):
    got, got_cur = paid if got is None else got, got_cur or cur
    return f"2022/09/{ts},{BANK[a]},{a},{BANK[b]},{b},{got},{got_cur},{paid},{cur},{fmt},{label}"


ROWS = [
    # train: the only yen-to-dollar transfer says 1,000 yen = 10 dollars
    tx("01 10:00", "A", "B", 100, "ACH", 1),
    tx("01 11:00", "A", "C", 1000, "Cheque", cur="Yen", got=10, got_cur="US Dollar"),
    tx("02 10:00", "B", "A", 50, "Cash"),
    tx("02 12:00", "D", "D", 5, "ACH"),
    # validation
    tx("03 09:00", "B", "A", 200, "ACH"),
    tx("03 10:00", "A", "B", 30, "ACH"),
    tx("03 11:00", "A", "E", 15000, "Cheque", 1, cur="Yen"),
    tx("03 12:00", "A", "A", 7, "Wire"),
    tx("03 13:00", "E", "D", 20, "Credit Card"),
    # test and stress
    tx("04 09:00", "A", "E", 999, "ACH", 1),
    tx("05 09:00", "E", "A", 1, "ACH", 1),
]
NAN = float("nan")


class Built:
    def __init__(self, tmp_path, rows=ROWS, name="x", cuts=None):
        self.con = build(tmp_path, rows, name)
        if cuts:
            splits.build_splits(self.con, tmp_path / f"{name}_patterns.txt", **cuts)
        self.dir = tmp_path / f"{name}_features"
        self.manifest = tmp_path / f"{name}_features.json"
        self.log = tmp_path / f"{name}_log.md"
        out, manifest = tmp_path / f"{name}_splits", tmp_path / f"{name}.json"
        splits.save_splits(self.con, out)
        splits.write_manifest(self.con, manifest)
        self.files = dict(out_dir=out, manifest_path=manifest, log_path=self.log)
        self.rates = features.fit_rates(self.con, **self.files)
        self.banks = features.fit_bank_sizes(self.con, **self.files)

    def features(self, part="validation", **kw):
        return features.build_features(self.con, part, self.rates, self.banks, **self.files, **kw)

    def account(self, letter, part="validation", day=None):
        ids = self.con.execute("SELECT node_id FROM accounts WHERE account = ?", [letter]).df().iloc[0, 0]
        f = self.features(part)
        f = f[f["node_id"] == ids]
        return (f if day is None else f[f["day"] == pd.Timestamp(day)]).iloc[0]

    def save(self):
        frames = {p: self.features(p) for p in features.BUILT_PARTS}
        features.save_features(self.con, frames, self.rates, self.banks, "split-checksum", self.dir, self.manifest)
        return dict(features_dir=self.dir, manifest_path=self.manifest)


@pytest.fixture
def b(tmp_path):
    return Built(tmp_path)


def check(row, **want):
    got = {k: float(row[k]) for k in want}
    assert got == pytest.approx({k: float(v) for k, v in want.items()}, nan_ok=True)


# --- hand-computed values ---

def test_rates_are_total_dollars_over_total_currency(tmp_path):
    rows = ROWS[:4] + [tx("02 13:00", "C", "B", 30, "Cheque", got=2000, got_cur="Yen")] + ROWS[4:]
    # (10 + 30) dollars / (1,000 + 2,000) yen, whichever side the dollars are on
    assert Built(tmp_path, rows).rates == {"US Dollar": 1.0, "Yen": pytest.approx(40 / 3000)}


def test_activity_today(b):
    check(b.account("A"), out_count=2, in_count=1, self_count=1, partners=2, out_partners=2,
          in_partners=1, partner_banks=2)


def test_payment_types_today(b):
    check(b.account("A"), ach_out=1, ach_in=1, ach_share=0.5, cheque_count=1, credit_card_count=0,
          cash_count=0, wire_count=1, bitcoin_count=0)


def test_dollars_today_with_yen_converted_and_self_transfer_left_out(b):
    check(b.account("A"), usd_out=30 + 150, usd_in=200, max_usd_out=150, max_usd_in=200,
          max_usd_ach=200, max_match=0.75, total_match=0.9)


def test_two_days_before(b):
    check(b.account("A"), prev_out_count=2, prev_in_count=1, prev_partners=2, prev_ach_count=1,
          prev_usd_out=110, prev_usd_in=50)


def test_new_partners_are_those_not_seen_in_the_two_days_before(b):
    check(b.account("A"), new_partners=1, new_partner_share=0.5)  # E is new, B is not


def test_zero_is_a_fact_and_empty_means_no_answer(b):
    # D only received 20 dollars by credit card; before that it only paid itself
    check(b.account("D"), out_count=0, usd_out=0, prev_out_count=0, prev_ach_count=0, prev_usd_out=0,
          max_usd_out=NAN, max_usd_ach=NAN, max_match=NAN, total_match=NAN, new_partner_share=1)


def test_days_without_a_full_window_have_empty_history(b):
    d = b.account("D", "train", "2022-09-02")
    check(d, self_count=1, partners=0, ach_share=1, prev_out_count=NAN, prev_usd_in=NAN,
          new_partners=NAN, new_partner_share=NAN)


# --- nothing from the future, nothing forbidden ---

def test_deleting_later_rows_changes_no_earlier_feature(b, tmp_path):
    cut = Built(tmp_path, ROWS[:-2], "cut")
    for part in ("train", "validation"):
        pd.testing.assert_frame_equal(b.features(part), cut.features(part))


def test_a_day_does_not_see_the_next_day_inside_the_same_part(tmp_path):
    # train is Sep 1-4 here, so Sep 3 has a full history AND a later day in its own part
    cuts = dict(train_end="2022-09-04", val_end="2022-09-05", test_end="2022-09-06")
    full = Built(tmp_path, ROWS, "full", cuts).features("train")
    cut = Built(tmp_path, ROWS[:9], "cut", cuts).features("train")  # Sep 4 and later never happened
    sep3 = [f[f["day"] <= "2022-09-03"].reset_index(drop=True) for f in (full, cut)]
    assert sep3[0]["prev_out_count"].notna().any() and (full["day"] == "2022-09-04").any()
    pd.testing.assert_frame_equal(*sep3)


def test_only_the_approved_columns_and_no_banned_name(b):
    assert list(b.features().columns) == ["node_id", "day", *features.FEATURES]
    assert len(features.FEATURES) == 36 and features.FEATURES[:30] == features.DAY6_FEATURES
    banned = {"label", "is_hub", "typology", "sent_laundering", "received_laundering", "pass_through",
              "touches_listed", "touches_unlisted", "only_via_hub", "continuing", "part", "ts",
              "bank", "account", "account_key", "node_id", "day"}
    assert not banned & set(features.FEATURES)


def test_an_extra_column_cannot_be_saved(b):
    frames = {p: b.features(p) for p in features.BUILT_PARTS}
    frames["train"]["label"] = 1
    with pytest.raises(ValueError, match="approved"):
        features.save_features(b.con, frames, b.rates, b.banks, "x", b.dir, b.manifest)


def test_labels_typology_and_hub_tag_are_never_read(b):
    before = {p: b.features(p) for p in features.BUILT_PARTS}
    b.con.execute("UPDATE accounts SET is_hub = NOT is_hub")
    b.con.execute("UPDATE transaction_labels SET typology = 'changed', label = 1 - label")
    b.con.execute("UPDATE account_day_labels SET label = 1 - label, touches_listed = 1")
    b.con.execute("UPDATE transactions SET is_laundering = 1 - is_laundering")
    for part, f in before.items():
        pd.testing.assert_frame_equal(f, b.features(part))


def test_rates_come_from_train_only(b):
    b.con.execute("UPDATE transactions SET amount_paid = amount_paid * 7 WHERE ts >= '2022-09-03'")
    assert features.fit_rates(b.con, **b.files) == b.rates


def test_a_currency_without_a_train_rate_stops_the_build(b):
    b.con.execute("UPDATE transactions SET payment_currency = 'Euro' WHERE ts >= '2022-09-03'")
    with pytest.raises(Exception, match="no TRAIN rate"):
        b.features()


# --- the lock ---

@pytest.mark.parametrize("part", ["test", "stress"])
def test_locked_parts_refuse_without_a_reason(b, part):
    with pytest.raises(splits.TestLocked):
        b.features(part)
    assert not b.log.exists()


def test_locked_part_can_be_built_later_but_never_saved(b):
    f = b.features("test", unlock_reason="unit test on fake rows")
    assert f["out_count"].sum() == 1 and "unit test on fake rows" in b.log.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="train and validation"):
        features.save_features(b.con, {"test": f}, b.rates, b.banks, "x", b.dir, b.manifest)
    with pytest.raises(splits.TestLocked):
        features.load_features("test", b.dir, b.manifest)


def test_no_locked_feature_file_exists_in_this_project():
    folder = Path(__file__).resolve().parents[1] / "data" / "features"
    assert not [p.name for p in folder.glob("*") if p.stem not in (*features.BUILT_PARTS, "bank_sizes")]


# --- saving and loading ---

def test_saved_features_come_back_unchanged_with_the_rates(b):
    where = b.save()
    pd.testing.assert_frame_equal(features.load_features("validation", **where), b.features())
    m = json.loads(b.manifest.read_text(encoding="utf-8"))
    assert m["usd_rates"] == b.rates and m["features"] == list(features.FEATURES)


def test_train_leaves_out_the_days_without_full_history_unless_asked(b):
    where = b.save()
    assert len(features.load_features("train", **where)) == 0  # this tiny train is only Sep 1-2
    assert len(features.load_features("train", **where, short_history=True)) == len(b.features("train"))


def test_a_changed_file_is_refused(b):
    where = b.save()
    f = b.features()
    f.loc[0, "out_count"] += 1
    b.con.register("changed", f)
    db.export_parquet(b.con, "changed", b.dir / "validation.parquet", ("changed",))
    with pytest.raises(features.FeatureMismatch):
        features.load_features("validation", **where)


# --- too good to be true, and drift ---

def test_alarm_fires_on_a_copy_of_the_label_and_not_on_noise():
    rng = np.random.default_rng(0)
    y = (rng.random(20_000) < 0.004).astype(int)
    f = pd.DataFrame({"copy": y, "opposite": -y, "noise": rng.random(len(y)), "half_empty": np.where(y, np.nan, 1.0)})
    s = features.single_feature_scores(f, y).set_index("feature")
    assert s["alarm"].to_dict() == {"copy": True, "opposite": True, "noise": False, "half_empty": True}


def test_daily_profile_shows_median_and_empty_share(b):
    p = features.daily_profile(b.features()).set_index("feature")
    assert p.loc["in_count", "median"] == 1 and p.loc["in_count", "empty_share"] == 0
    assert p.loc["max_match", "empty_share"] == pytest.approx(1 / 4)  # A, B and E have both sides; D does not
