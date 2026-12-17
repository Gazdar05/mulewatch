"""Tests for the column lists and day lists of scripts/evaluate_tree.py (no data needed)."""

import importlib.util
from pathlib import Path

import pandas as pd

from mulewatch import features, model

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_tree.py"
spec = importlib.util.spec_from_file_location("evaluate_tree", SCRIPT)
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def test_column_lists():
    F = set(features.FEATURES)
    assert set(ev.ACH) <= F and len(ev.ACH) == 5
    assert all("ach" in c for c in ev.ACH)
    assert len(F - set(ev.NEW_PARTNER)) == 38
    assert len(F - set(ev.LOOK_BACK)) == 26 and len(set(ev.LOOK_BACK)) == 14
    assert set(ev.LOOK_BACK) <= F


def test_ach_list_covers_every_column_named_after_ach():
    assert {c for c in features.FEATURES if "ach" in c} == set(ev.ACH)


def test_calendar_fits_only_on_earlier_training_days():
    for fit_days, day in ev.CALENDAR:
        fit = pd.to_datetime(fit_days)
        assert fit.max() < pd.Timestamp(day) <= pd.Timestamp(model.LEARN_END)
        assert fit.min() >= pd.Timestamp(model.LEARN_START)


def test_five_fixed_seeds():
    assert ev.SEEDS == (1, 2, 3, 4, 5)
