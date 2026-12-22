"""The "no look-back" test must blank every column that the feature SQL builds from earlier days."""

import importlib.util
import re
from pathlib import Path

from mulewatch import features, partners

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def guarded():
    sql = (ROOT / "src" / "mulewatch" / "sql" / "features_account_day.sql").read_text(encoding="utf-8")
    return set(re.findall(r"CASE WHEN is_full THEN.* AS (\w+)", sql))


def test_the_list_is_every_column_that_needs_the_two_days_before():
    d = load("diagnose_gnn_shift")
    assert set(d.LOOKBACK) == guarded() and len(d.LOOKBACK) == 14 and set(d.LOOKBACK) <= set(features.FEATURES)


def test_trees_drop_the_same_columns_and_their_partner_summaries():
    t = load("diagnose_lookback_trees")
    assert len(t.COLUMNS["tree"]) == 26 and len(t.COLUMNS["partner"]) == 26 + 46 - 12
    assert not [c for c in t.COLUMNS["partner"] if any(c == h or c.endswith(("_mean_" + h, "_max_" + h)) or c.endswith(("er_" + h, "ee_" + h)) for h in guarded())]
    assert set(partners.GROUPS["link"]) <= set(t.COLUMNS["partner"])
