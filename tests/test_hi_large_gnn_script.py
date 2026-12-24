"""scripts/hi_large_gnn.py: each week's model stops learning 7 full days before it scores, on the same days as the tree."""

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import hi_large_dev as dev  # noqa: E402
import hi_large_gnn as lg  # noqa: E402


def test_weeks_and_their_learning_days():
    assert [lg.until_of(w) for w in "123"] == ["2022-08-21", "2022-08-28", "2022-09-04"]
    for w, days in lg.WEEKS.items():
        assert len(days) == 7 and (pd.Timestamp(days[0]) - pd.Timestamp(lg.until_of(w))).days == 8
        for length in (6, 7, 14):
            learn = dev.window(lg.until_of(w), length)
            assert len(learn) == length and learn[-1] == lg.until_of(w) and learn[0] >= dev.FIRST
    assert sorted(lg.WEEKS["1"] + lg.WEEKS["2"]) == dev.CHECK and lg.WEEKS["3"] == dev.CONFIRM


def test_tree_and_gnn_of_one_day_learned_from_the_same_days(monkeypatch):
    asked = []
    monkeypatch.setattr(dev, "load", lambda p: asked.append(p.name))
    for kind in ("partner", "gnn"):
        lg.of_day(kind, 7)("2022-09-07")
    assert asked == [f"scores_{k}-L7-2022-08-28-s{s}-2022-09-07.parquet" for k in ("partner", "gnn") for s in (0, 1, 2)]


def test_graphs_are_kept_while_a_seed_still_needs_them(tmp_path, monkeypatch):
    monkeypatch.setattr(dev, "OUT", tmp_path)
    monkeypatch.setattr(dev, "MODELS", tmp_path)
    monkeypatch.setattr(dev, "choice", lambda name: 7)
    lg.folder("1", 7).mkdir()
    with pytest.raises(SystemExit, match="still need"):
        lg.tidy("1")
    for s in lg.SEEDS:
        (tmp_path / f"{lg.name_of('1', 7)}-s{s}.pt").write_bytes(b"x")
    lg.tidy("1")
    assert not lg.folder("1", 7).exists()
