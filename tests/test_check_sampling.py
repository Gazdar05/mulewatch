"""Day 13 check script helpers (scripts/check_sampling.py), on toy data worked out by hand."""

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_sampling as cs  # noqa: E402
from test_graph import D5, minute, toy_edges, toy_rows, toy_transforms  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None


def hub_toy() -> pd.DataFrame:
    """Hub 5: on Sep 4 and Sep 5 it pays accounts 1 and 2; account 3 pays 4 on Sep 5; 4 pays itself."""
    rows = [(1, 5, 1, minute(4, 9, 0)), (2, 5, 2, minute(4, 9, 1)), (3, 5, 1, minute(5, 9, 0)),
            (4, 5, 2, minute(5, 9, 1)), (5, 3, 4, minute(5, 10, 0)), (6, 4, 4, minute(5, 11, 0)),
            (7, 0, 5, minute(6, 0, 0))]  # Sep 6 00:00: outside the Sep 5 window
    return pd.DataFrame({"row_id": [r[0] for r in rows], "src": [r[1] for r in rows], "dst": [r[2] for r in rows],
                         "t": [r[3] for r in rows], "usd": 1.0, "payment_format": "ACH",
                         "self_transfer": [int(r[1] == r[2]) for r in rows]})


def test_hub_numbers_by_hand():
    got = cs.hub_numbers(hub_toy(), {5}, D5)
    assert got["transfers"] == 6 and got["self_transfers"] == 1 and got["touching_hub"] == 4
    assert got["busiest_hub_degree"] == got["quietest_hub_degree"] == 4
    assert got["highest_non_hub_degree"] == 2  # accounts 1 and 2 (self-transfer of 4 not counted)
    assert got["seeds"] == 4 and got["seeds_next_to_hub"] == 2  # 1, 2, 3, 4 active on Sep 5; 1 and 2 near the hub


def test_hub_partners_by_day_finds_the_repeat():
    by_day = cs.hub_partners_by_day(hub_toy(), {5}).set_index("day")
    assert by_day.loc["2022-09-04", "partners"] == by_day.loc["2022-09-05", "partners"] == frozenset({1, 2})
    assert by_day.loc["2022-09-04", "weekday"] == "Sunday"
    assert by_day.loc["2022-09-06", "partners"] == frozenset({0})


def test_coverage_rows_split_hubs_and_non_hubs():
    rows = cs.coverage_rows(hub_toy(), D5, {5}, n_nodes=6)
    hub = [r for r in rows if r["accounts_kind"] == "hub" and r["direction"] == "hears_from_payees" and r["budget"] == 5]
    assert hub[0]["accounts"] == 1 and hub[0]["transfers"] == 4  # the hub paid 4 times in the window
    non = [r for r in rows if r["accounts_kind"] == "non_hub" and r["direction"] == "hears_from_payers"
           and r["budget"] == 5]
    assert non[0]["transfers"] == 6 and non[0]["accounts"] == 3  # 1, 2 and 4 receive


def test_seeds_have_no_label_and_no_hub():
    rows = toy_rows(D5)
    seeds = cs.seeds_of(rows, {5}, D5)
    assert list(seeds.columns) == ["node_id", "day"] and seeds["node_id"].tolist() == [1, 3]


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed (CI)")
def test_real_checks_pass_on_toy_and_catch_a_future_leak(monkeypatch):
    result, _ = cs.real_checks(toy_edges(), toy_rows(D5), toy_transforms(), D5, {5}, n_nodes=6, n_compare=1)
    assert result["every_seed_once"] and result["full_identical_without_future"]
    assert result["first_1_sampled_identical_without_future"]
    # planted: the window leaks the next day; the time guard must stop the run
    monkeypatch.setattr(cs.graph, "window_edges",
                        lambda e, day, window=3: e[e["t"] < (cs.graph.day_index(day) + 2) * 1440])
    future = pd.DataFrame({"row_id": [9], "src": [1], "dst": [3], "t": [minute(6, 0, 0)], "usd": [1.0],
                           "payment_format": ["ACH"], "self_transfer": [0]})
    with pytest.raises(cs.sampling.LeakError):
        cs.real_checks(pd.concat([toy_edges(), future], ignore_index=True), toy_rows(D5), toy_transforms(),
                       D5, {5}, n_nodes=6, n_compare=1)
