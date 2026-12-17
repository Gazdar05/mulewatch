"""Day 12 build script helpers: edge checksum and the independent window check."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_graph as bg  # noqa: E402
from test_graph import minute, toy_edges  # noqa: E402


def test_checksum_ignores_row_order_and_sees_any_change():
    e = toy_edges()
    assert bg.edges_checksum(e) == bg.edges_checksum(e.sample(frac=1, random_state=1))
    changed = e.copy()
    changed.loc[0, "usd"] += 0.01
    assert bg.edges_checksum(e) != bg.edges_checksum(changed)


def test_window_check_agrees_on_toy_data():
    got = bg.window_check(toy_edges(), "2022-09-05")
    assert got["ok"] and got["edges"] == 3
    assert got["first_minute"] == minute(3, 0, 0) and got["last_minute"] == minute(5, 23, 59)


def test_window_check_catches_a_wrong_window(monkeypatch):
    monkeypatch.setattr(bg.graph, "window_edges", lambda edges, day, window=3: edges)  # planted: no filter
    assert not bg.window_check(toy_edges(), "2022-09-05")["ok"]


def test_future_check_passes_and_catches(monkeypatch):
    assert bg.future_check(toy_edges(), "2022-09-05")
    monkeypatch.setattr(bg.graph, "window_edges",
                        lambda edges, day, window=3: edges[edges["t"] >= int(edges["t"].max()) - 3 * 1440])
    assert not bg.future_check(toy_edges(), "2022-09-05")


def test_seed_keys_checksum_is_order_free():
    a = pd.DataFrame({"node_id": [3, 1], "day": pd.to_datetime(["2022-09-05", "2022-09-04"])})
    assert bg.keys_checksum(a) == bg.keys_checksum(a.iloc[::-1])
    assert len(bg.keys_checksum(a)) == 64
    assert bg.keys_checksum(a) != bg.keys_checksum(a.assign(node_id=[3, 2]))
