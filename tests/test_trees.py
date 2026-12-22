"""Release 2 trees (src/mulewatch/trees.py)."""

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mulewatch import features, trees

ROOT = Path(__file__).resolve().parents[1]
CFG = tomllib.loads((ROOT / "configs" / "release2.toml").read_text(encoding="utf-8"))
SETTINGS = {n: CFG["tree"]["common"] | s for n, s in CFG["tree"]["settings"].items()}
COLS = list(features.FEATURES[:3])


@pytest.fixture(scope="module")
def rows():
    rng = np.random.default_rng(0)
    n = 60_000
    f = pd.DataFrame(rng.normal(size=(n, 3)), columns=COLS)
    f["label"] = (rng.random(n) < 0.004 * np.exp(f[COLS[0]] - 0.5)).astype(int)
    return f.assign(node_id=np.arange(n), day=pd.Timestamp("2022-09-04"))


def test_a_weighted_tree_starts_sanely_and_the_old_start_explodes(rows):
    import lightgbm as lgb
    b = trees.fit(rows, COLS, SETTINGS["T3"], 0, "2022-09-05")
    assert trees.score(b, rows, COLS)["score"].max() < CFG["stop"]["max_raw_score"]
    data = lgb.Dataset(rows[COLS].to_numpy(), label=rows["label"].to_numpy())
    old = lgb.train({"objective": "binary", "scale_pos_weight": 250.0, "min_child_samples": 200, "num_leaves": 15, "verbose": -1,
                     "learning_rate": 1.0}, data, 1).predict(rows[COLS].to_numpy(), raw_score=True)
    new = lgb.train({"objective": "binary", "scale_pos_weight": 250.0, "min_child_samples": 200, "num_leaves": 15, "verbose": -1,
                     "learning_rate": 1.0, "boost_from_average": False}, data, 1).predict(rows[COLS].to_numpy(), raw_score=True)
    assert np.ptp(old) > 5 * np.ptp(new)  # the fault of release 1: a huge first step


def test_the_same_seed_gives_the_same_scores(rows):
    a, b = (trees.score(trees.fit(rows, COLS, SETTINGS["T2"], 1, "2022-09-05"), rows, COLS)["score"] for _ in range(2))
    assert (a == b).all()


@pytest.mark.parametrize("bad", ["node_id", "day", "label", "is_hub", "ring", "listed"])
def test_ids_days_labels_and_tags_are_refused(rows, bad):
    with pytest.raises(trees.NotAllowed):
        trees.fit(rows.assign(is_hub=0, ring=0, listed=0), [*COLS, bad], SETTINGS["T2"], 0, "2022-09-05")


def test_a_row_of_the_check_day_is_refused(rows):
    with pytest.raises(trees.NotAllowed):
        trees.fit(rows, COLS, SETTINGS["T2"], 0, "2022-09-04")


def test_every_recipe_has_six_distinct_settings():
    for recipe in ("tree", "partner", "gnn"):
        s = [str(sorted((CFG[recipe].get("common", {}) | x).items())) for x in CFG[recipe]["settings"].values()]
        assert len(s) == len(set(s)) == 6


def test_the_runner_loads_and_refuses_a_closed_day():
    import importlib.util
    spec = importlib.util.spec_from_file_location("release2_dev", ROOT / "scripts" / "release2_dev.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    with pytest.raises(PermissionError):
        runner.load("2022-09-09")


def test_the_hi_medium_runner_trains_the_same_tree_and_a_longer_one_starts_with_it(rows):
    import importlib.util
    import lightgbm as lgb
    spec = importlib.util.spec_from_file_location("hi_medium_trees", ROOT / "scripts" / "hi_medium_trees.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    want = trees.score(trees.fit(rows, COLS, SETTINGS["T2"], 1, "2022-09-05"), rows, COLS)["score"].to_numpy()
    data = lgb.Dataset(rows[COLS].to_numpy("float64"), label=rows["label"].to_numpy(), feature_name=COLS, params={"min_data_in_leaf": 200}).construct()
    b = lgb.train(m.params(rows["label"].to_numpy(), 1), data, num_boost_round=600)
    assert (b.predict(rows[COLS].to_numpy("float64"), raw_score=True, num_iteration=300) == want).all()
    assert len(m.COLUMNS["tree"]) == 40 and len(m.COLUMNS["partner"]) == 86
    with pytest.raises(PermissionError):
        m.read("rows", "2022-09-12")
