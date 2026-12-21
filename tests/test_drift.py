"""Day 24: in-house drift check (src/mulewatch/drift.py), on toy data only."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from mulewatch import drift

ROOT = Path(__file__).resolve().parents[1]
RNG = np.random.default_rng(0)


def test_identical_data_gives_psi_0_and_d_0():
    x = RNG.normal(size=5000)
    edges = drift.fit_edges(x)
    assert drift.psi(x, x, edges) == 0.0
    assert drift.ks_d(x, x) == 0.0


def test_a_shift_of_one_standard_deviation_is_large_and_notable():
    ref, cmp_ = RNG.normal(size=20000), RNG.normal(size=20000) + 1.0
    edges = drift.fit_edges(ref)
    assert drift.psi_label(drift.psi(ref, cmp_, edges)) == "large"
    assert drift.ks_label(drift.ks_d(ref, cmp_)) == "notable"


def test_two_samples_from_the_same_distribution_are_small():
    ref, cmp_ = RNG.normal(size=50000), RNG.normal(size=50000)
    assert drift.psi_label(drift.psi(ref, cmp_, drift.fit_edges(ref))) == "small"
    assert drift.ks_label(drift.ks_d(ref, cmp_)) == "-"


def test_ks_d_equals_scipy_on_random_data_with_ties():
    a = RNG.integers(0, 20, size=3000).astype(float)
    b = RNG.integers(2, 25, size=2000).astype(float)
    assert drift.ks_d(a, b) == pytest.approx(stats.ks_2samp(a, b).statistic, abs=1e-12)
    c, d = RNG.normal(size=1000), RNG.standard_t(3, size=1500)
    assert drift.ks_d(c, d) == pytest.approx(stats.ks_2samp(c, d).statistic, abs=1e-12)


def test_ks_ignores_empty_values():
    a = RNG.normal(size=1000)
    b = np.concatenate([a, np.full(500, np.nan)])
    assert drift.ks_d(a, b) == 0.0


def test_empty_values_have_their_own_bin():
    ref = RNG.normal(size=4000)
    half_empty = ref.copy()
    half_empty[: 2000] = np.nan
    edges = drift.fit_edges(ref)
    shares = drift.bin_shares(half_empty, edges)
    assert shares[-1] == pytest.approx(0.5)  # the empty bin is last
    assert drift.psi_label(drift.psi(ref, half_empty, edges)) == "large"


def test_bins_are_closed_on_the_right_and_collapse_on_repeated_values():
    ref = np.array([0.0] * 80 + [1.0] * 10 + [2.0] * 10)  # 80% zeros: most deciles are 0
    edges = drift.fit_edges(ref)
    assert list(edges) == sorted(set(edges)) and 0.0 in edges
    shares = drift.bin_shares(ref, edges)
    assert len(shares) == len(edges) + 2  # bins between cut points, plus the empty bin
    assert shares[0] == pytest.approx(0.8)  # (-inf, 0] holds every zero
    assert shares.sum() == pytest.approx(1.0)


def test_cut_points_come_from_the_reference_only():
    ref, other = RNG.normal(size=3000), RNG.normal(size=3000) + 5
    assert np.array_equal(drift.fit_edges(ref), np.unique(np.quantile(ref, np.linspace(0.1, 0.9, 9))))
    assert not np.array_equal(drift.fit_edges(ref), drift.fit_edges(other))


def test_an_empty_bin_on_one_side_gives_a_finite_psi():
    ref = RNG.normal(size=3000)
    cmp_ = np.full(3000, 10.0)  # everything in the last bin
    value = drift.psi(ref, cmp_, drift.fit_edges(ref))
    assert np.isfinite(value) and value > 0.25


def test_labels_follow_the_rule():
    assert [drift.psi_label(v) for v in (0.0999, 0.10, 0.25, 0.2501)] == ["small", "moderate", "moderate", "large"]
    assert [drift.ks_label(v) for v in (0.10, 0.1001)] == ["-", "notable"]


def test_table_has_one_row_per_column_in_order_with_empty_shares():
    ref = pd.DataFrame({"b": RNG.normal(size=500), "a": RNG.normal(size=500)})
    cmp_ = ref.copy()
    cmp_.loc[:99, "a"] = np.nan
    t = drift.drift_table(ref, cmp_, ["b", "a"])
    assert list(t.column) == ["b", "a"]
    assert t.loc[t.column == "b", "psi"].item() == 0.0 and t.loc[t.column == "b", "ks_d"].item() == 0.0
    assert t.loc[t.column == "a", "empty_share_compared"].item() == pytest.approx(0.2)
    assert t.loc[t.column == "a", "empty_share_reference"].item() == 0.0


def test_the_rule_file_is_committed_unchanged_and_says_what_the_code_uses():
    assert drift.rule_problems(ROOT) == []
    rule = json.loads((ROOT / drift.RULE_FILE).read_text(encoding="utf-8"))
    assert "0.0001" in rule["psi"]["smoothing"] and drift.SMOOTHING == 0.0001
    assert rule["psi"]["labels"]["large"] == "PSI > 0.25" and rule["ks"]["label"] == "notable if D > 0.10"


def test_an_edited_rule_is_flagged():
    assert drift.rule_text_problems('{"a": 1}\n', '{"a": 2}\n')
    assert drift.rule_text_problems(None, "{}")
    assert drift.rule_text_problems('{"a": 1}\r\n', '{"a": 1}\n') == []


def test_the_table_uses_the_reference_cut_points_not_the_compared_ones():
    ref = pd.DataFrame({"x": RNG.normal(size=4000)})
    cmp_ = pd.DataFrame({"x": RNG.normal(size=4000) * 3 + 2})
    got = drift.drift_table(ref, cmp_, ["x"]).psi.item()
    assert got == drift.psi(ref.x, cmp_.x, drift.fit_edges(ref.x))
    assert got != drift.psi(ref.x, cmp_.x, drift.fit_edges(cmp_.x))
