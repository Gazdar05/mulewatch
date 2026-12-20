"""Day 17b: tree v2, a regularised LightGBM with the same 8-try budget as the GNN. Rules: docs/tree_v2_definition.md.
Each test was proved by a planted bug that made it fail.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import train_tree_v2 as t2  # noqa: E402

from mulewatch import features, model  # noqa: E402

V1 = {"lambda_l2": 0.0, "min_sum_hessian_in_leaf": 1e-3, "max_delta_step": 0.0, "learning_rate": 0.05}


# ---------------------------------------------------------------- settings

def test_the_grid_is_the_approved_36_settings_and_holds_v1():
    cfg = t2.load_config()
    grid = t2.grid(cfg)
    assert len(grid) == 36 and len({tuple(s.values()) for s in grid}) == 36
    assert {s["lambda_l2"] for s in grid} == {0, 1, 10}
    assert {s["min_sum_hessian_in_leaf"] for s in grid} == {1e-3, 1, 10}
    assert {s["max_delta_step"] for s in grid} == {0, 1} and {s["learning_rate"] for s in grid} == {0.05, 0.1}
    assert cfg["fixed"] == {"num_leaves": 15, "min_leaf": 200, "max_rounds": 3000, "stop_after": 100}
    assert cfg["stability"] == {"max_raw_score": 30.0}
    assert V1 in grid and cfg["v1"] == V1


def test_only_the_approved_settings_can_be_changed():
    rows = learning_rows()
    with pytest.raises(ValueError, match="num_leaves"):
        model.fit(rows, features.FEATURES, 15, 200, 5, extra={"num_leaves": 63})
    with pytest.raises(ValueError, match="scale_pos_weight"):
        model.fit(rows, features.FEATURES, 15, 200, 5, extra={"scale_pos_weight": 1.0})


def learning_rows(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    x = pd.DataFrame({c: rng.normal(size=n) for c in features.FEATURES})
    y = (x[features.FEATURES[0]] > 2).astype(int)
    return x.assign(node_id=range(n), day=pd.Timestamp("2022-09-04"), label=y)


def test_extra_settings_reach_lightgbm_and_v1_settings_change_nothing():
    rows = learning_rows()
    plain = model.score(model.fit(rows, features.FEATURES, 15, 50, 20), rows, features.FEATURES, raw=True)
    same = model.score(model.fit(rows, features.FEATURES, 15, 50, 20, extra=V1), rows, features.FEATURES, raw=True)
    tight = model.score(model.fit(rows, features.FEATURES, 15, 50, 20, extra=V1 | {"lambda_l2": 1000.0}), rows,
                        features.FEATURES, raw=True)
    assert model.score_checksum(plain) == model.score_checksum(same)  # v1's values written out are still v1
    assert tight["score"].abs().max() < plain["score"].abs().max()  # the penalty pulls the scores in


# ---------------------------------------------------------------- the stability filter and the 8 tries

def holdout(n=12, **change):
    rows = [dict(t2.grid(t2.load_config())[i], pr_auc_all=0.40 - 0.01 * i, max_raw_check=10.0, best_round=100 + i)
            for i in range(n)]
    for i, values in change.get("rows", {}).items():
        rows[i] |= values
    return pd.DataFrame(rows)


def test_pick_tries_takes_the_8_best_stable_settings():
    h = holdout(rows={0: {"max_raw_check": 30.1}, 1: {"max_raw_check": 30.0}})
    got = t2.pick_tries(h, max_raw=30.0)
    assert got["best_round"].tolist() == list(range(101, 109))  # 30.0 is allowed, 30.1 is not
    with pytest.raises(SystemExit, match="only 7 stable"):
        t2.pick_tries(holdout(n=7), max_raw=30.0)


# ---------------------------------------------------------------- rule P for tree v2

def test_rule_p_takes_the_fewest_changes_from_v1_then_the_smaller_values():
    def t(name, pr, **kw):
        return {"try": name, "pr_auc": pr, "pr_auc_low": round(pr - 0.03, 4)} | V1 | kw

    log = pd.DataFrame([t("best", 0.45, lambda_l2=10.0, learning_rate=0.1), t("one, larger", 0.43, lambda_l2=10.0),
                        t("one, smaller", 0.42, lambda_l2=1.0), t("v1, too low", 0.41)])
    assert t2.rule_p(log, V1) == "one, smaller"  # exactly at the lower end; v1 itself is below it
    assert t2.rule_p(log[log["try"] != "one, smaller"], V1) == "one, larger"
    assert t2.rule_p(log.assign(pr_auc_low=0.40), V1) == "v1, too low"  # no change at all is simplest


# ---------------------------------------------------------------- the headline rule (D17)

def test_tree_v2_is_the_headline_only_with_its_lower_end_above_v1():
    assert model.TREE_V1_PR_AUC == 0.3929
    assert model.headline_tree(0.3930) == "v2"
    assert model.headline_tree(0.3929) == "v1"  # equal is not above
    assert model.headline_tree(0.3800) == "v1"


# ---------------------------------------------------------------- what stays frozen, what is never read

def test_the_script_cannot_touch_v1_or_the_locked_parts():
    text = (ROOT / "scripts" / "train_tree_v2.py").read_text(encoding="utf-8")
    for word in ('"test"', '"stress"', "unlock_reason", "2022-09-09", "2022-09-1", "tree_day9", "model_plan.json",
                 "tt.MODEL_FILE", "tt.MANIFEST", "tt.PLAN"):
        assert word not in text
    assert t2.MODEL_FILE.name == "tree_v2.txt" and t2.MANIFEST.name == "tree_v2_manifest.json"
    assert t2.TRIES_FILE.name == "model_plan_v2_tries.json"


def test_every_step_logs_before_it_scores_validation():
    import inspect

    for step in (t2.step_tries, t2.step_final):
        code = inspect.getsource(step)
        assert 0 < code.index("log_read(") < code.index("metrics.evaluate("), step.__name__
        assert "frozen_plan(" in code


def test_the_committed_tries_file_is_what_the_rule_gives():
    import json

    if not t2.TRIES_FILE.exists():
        pytest.skip("not frozen yet")
    saved = json.loads(t2.TRIES_FILE.read_text(encoding="utf-8"))
    assert saved["tries"] == t2.make_plan(pd.read_csv(t2.HOLDOUT_CSV))["tries"]
