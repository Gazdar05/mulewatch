"""HI-Large: the day split of docs/hi_large_recipe.md, labels sealed from before the first test day, and dates before Sep 1."""

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mulewatch import db, features, partners, sealed
from test_sealed import HEADER, files  # noqa: F401  (the same made-up transfers)

ROOT = Path(__file__).resolve().parents[1]
CFG = tomllib.loads((ROOT / "configs" / "release3.toml").read_text(encoding="utf-8"))["days"]


def test_the_plan_equals_the_committed_settings():
    p = sealed.HI_LARGE
    assert list(p.learn) == CFG["develop"] and list(p.test) == CFG["test_a"] and str(p.sealed_from.date()) == CFG["sealed_from"]
    assert p.history_from == CFG["history_from"] and p.bank_count_end == CFG["bank_count_end"] == p.rates_before
    assert p.days("setup") == [] and len(p.days("learn")) == 42 and len(p.days("test")) == 21
    assert {pd.Timestamp(d).day_of_week for d in p.days("test")} == set(range(7))
    assert str(p.end.date()) == "2022-11-05"  # test B stays in the file, sealed


@pytest.mark.parametrize("day", ["2022-08-07", "2022-09-19", "2022-09-25", "2022-09-26", "2022-10-16", "2022-10-20", "2022-10-24", "2022-11-04", "2022-11-05"])
def test_no_day_outside_development_can_be_built(day):
    with pytest.raises(sealed.Sealed):
        sealed.HI_LARGE.check(day)


def test_the_old_plan_means_what_it_meant():
    p = sealed.HI_MEDIUM
    assert (str(p.sealed_from.date()), p.bank_count_end, p.rates_before, str(p.end.date())) == ("2022-09-12", features.BANK_COUNT_END, "", "2022-09-17")


def shifted(files, tmp_path, months):  # noqa: F811
    for f in ("t.csv", "p.txt"):
        (tmp_path / f).write_text((files / f).read_text(encoding="utf-8").replace("2022/09/", f"2022/{months}/"), encoding="utf-8")
    return tmp_path


def build(folder, plan, out, day):
    con = db.connect(":memory:")
    sealed.load(con, folder / "t.csv", folder / "p.txt", plan)
    sealed.learn_constants(con, plan)
    sealed.build_day(con, day, plan, out)
    return con, {w: db.connect(":memory:").execute(f"SELECT * FROM read_parquet('{(out / f'{w}_{day}.parquet').as_posix()}')").df() for w in ("rows", "truth", "edges")}


def test_a_month_earlier_gives_the_same_columns(files, tmp_path):  # noqa: F811
    """Minutes count from Sep 1, so August is negative. The same transfers one month earlier must give the same inputs."""
    sep = sealed.Plan(("2022-09-03", "2022-09-04"), ("2022-09-05", "2022-09-05"), ("2022-09-06", "2022-09-07"))
    aug = sealed.Plan(("2022-08-03", "2022-08-04"), ("2022-08-05", "2022-08-05"), ("2022-08-06", "2022-08-07"), history_from="2022-08-01", bank_count_end="2022-08-03")
    _, a = build(files, sep, tmp_path / "a", "2022-09-05")
    _, b = build(shifted(files, tmp_path, "08"), aug, tmp_path / "b", "2022-08-05")
    columns = ["node_id", *features.FEATURES, *partners.COLUMNS]
    pd.testing.assert_frame_equal(a["rows"][columns], b["rows"][columns])
    assert a["truth"][["node_id", "label", "listed"]].equals(b["truth"][["node_id", "label", "listed"]])
    assert (a["edges"]["t"].to_numpy() - b["edges"]["t"].to_numpy() == 31 * 1440).all() and (b["edges"]["t"] < 0).all()


def test_labels_are_empty_from_the_seal_on_even_before_the_first_test_day(files):  # noqa: F811
    plan = sealed.Plan(("2022-09-03", "2022-09-04"), ("2022-09-05", "2022-09-04"), ("2022-09-07", "2022-09-07"), seal="2022-09-05")
    con = db.connect(":memory:")
    sealed.load(con, files / "t.csv", files / "p.txt", plan)
    assert con.execute("SELECT count(label) FROM transaction_labels WHERE ts >= '2022-09-05'").fetchone()[0] == 0
    assert con.execute("SELECT count(label) FROM transaction_labels WHERE ts < '2022-09-05'").fetchone()[0] > 0
    con.execute("UPDATE transaction_labels SET label = 0 WHERE row_id = (SELECT min(row_id) FROM transaction_labels WHERE ts >= '2022-09-05')")
    with pytest.raises(sealed.Sealed):
        sealed.check_sealed(con, plan)


def test_rates_come_from_before_the_given_day_only(files):  # noqa: F811
    plan = sealed.Plan(("2022-09-03", "2022-09-04"), ("2022-09-05", "2022-09-05"), ("2022-09-06", "2022-09-07"), rates_before="2022-09-03")
    con = db.connect(":memory:")
    sealed.load(con, files / "t.csv", files / "p.txt", plan)
    first = sealed.learn_constants(con, plan)["rates"]
    con.execute("UPDATE transactions SET amount_received = amount_received * 3 WHERE ts >= '2022-09-03'")
    assert sealed.learn_constants(con, plan)["rates"] == first
    assert np.isfinite(list(first.values())).all()


def test_the_data_card_and_the_manifest_agree_and_show_no_sealed_count():
    import json

    m = json.loads((ROOT / "docs" / "hi_large_manifest.json").read_text(encoding="utf-8"))
    card = (ROOT / "docs" / "data_card.md").read_text(encoding="utf-8").split("## HI-Large")[1]
    c = m["counts"]
    for n in (c["transfers"], c["accounts"], c["laundering"], c["transfers_after_end"]):
        assert f"{n:,}" in card
    assert f"1 in {c['transfers'] / c['laundering']:.0f}" in card and not any(m["empty_values"].values())
    assert sum(m["transfers_per_day"].values()) + c["transfers_after_end"] == c["transfers"]
    days = m["laundering_transfers_per_open_day"]
    assert max(days) == "2022-09-18" and len(days) == 49  # a count of a sealed day may not be written anywhere
