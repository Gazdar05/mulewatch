"""The label-free drift report of HI-Medium: it sees a real change, separates weekends, and reads no closed day."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("lightgbm")
import hi_medium_drift as hd  # noqa: E402


def reader(change=lambda day, v: v):
    rng = np.random.default_rng(0)
    base = {d: rng.normal(size=4000) for pair in hd.VIEWS.values() for days in pair for d in days}
    return lambda c: {d: change(d, v) for d, v in base.items()}


def label(t, view, column="a"):
    return t[t["view"].str.startswith(view) & (t["column"] == column)]["psi_label"].item()


def test_the_same_kind_of_days_show_small_drift_everywhere():
    assert set(hd.table(reader(), ["a", "b"])["psi_label"]) == {"small"}


def test_a_quiet_weekend_is_not_called_drift_between_weekends():
    quiet = ("2022-09-03", "2022-09-04", "2022-09-10", "2022-09-11")
    t = hd.table(reader(lambda d, v: v - 3 if d in quiet else v), ["a"])
    assert label(t, "weekend") == "small" and label(t, "weekdays") == "small" and label(t, "all") == "large"


def test_a_changed_friday_is_seen():
    t = hd.table(reader(lambda d, v: v + 2 if d == "2022-09-09" else v), ["a"])
    assert label(t, "weekdays") == "large" and label(t, "weekend") == "small"


def test_no_test_day_and_no_label_is_read():
    days = {d for pair in hd.VIEWS.values() for ds in pair for d in ds}
    assert days == set(hd.hm.PLAN.days("learn") + hd.hm.PLAN.days("setup"))
    assert '"truth"' not in Path(hd.__file__).read_text(encoding="utf-8")


def test_a_blind_check_is_refused():
    with pytest.raises(ValueError, match="planted shift"):
        hd.self_check(np.zeros(100), "a")
