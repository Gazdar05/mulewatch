"""Day 15: scripts/gnn_validation.py. The tries are frozen and committed before validation is read, each
try runs once, every read is logged first, and validation rows reach the model without labels.
Each test was proved by a planted bug that made it fail (docs/gnn_definition.md, Day 15).
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gnn_validation as gv  # noqa: E402

from mulewatch import features, gnn, graph  # noqa: E402

try:
    HAS_TORCH = importlib.util.find_spec("torch") is not None
except ValueError:  # hidden by scripts/prepush_check.py
    HAS_TORCH = False
RUNS = ROOT / "docs" / "results" / "gnn_runs.csv"


# ---------------------------------------------------------------- the frozen tries file

def test_the_plan_is_the_top_8_of_the_day_14_grid_with_its_reason():
    plan = gv.make_plan(pd.read_csv(RUNS))
    assert len(plan["tries"]) == 8 and plan["selection"]["rule"] == "top 8"
    assert plan["selection"]["top8_span"] == pytest.approx(0.0460, abs=5e-5)
    assert plan["selection"]["seed_noise"] == pytest.approx(0.0146, abs=5e-5)
    assert plan["neighbour_budget_per_direction_per_step"] == 25 and plan["path"] == "sampled"
    runs = pd.read_csv(RUNS).set_index("run_id")
    for t in plan["tries"]:
        r = runs.loc[t["holdout_run"]]
        assert (t["hidden"], t["layers"], t["aggr"], t["lr"], t["epochs"]) == (
            r.hidden, r.layers, r.aggr, r.lr, r.best_epoch)  # epochs frozen, not rescaled
        assert t["training_config_sha256"] == r.config_sha256


def test_the_committed_tries_file_is_what_the_rule_gives():
    if not gv.TRIES_FILE.exists():
        pytest.skip("not frozen yet")
    saved = json.loads(gv.TRIES_FILE.read_text(encoding="utf-8"))
    again = gv.make_plan(pd.read_csv(RUNS))
    assert saved["tries"] == again["tries"] and saved["selection"] == again["selection"]


def _repo(tmp_path):
    def git(*a):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=tmp_path, check=True,
                       capture_output=True)
    git("init", "-q")
    f = tmp_path / "tries.json"
    f.write_text(json.dumps({"tries": [{"name": "a"}]}), encoding="utf-8")
    return f, git


def test_validation_is_refused_until_the_tries_file_is_committed(tmp_path):
    f, git = _repo(tmp_path)
    with pytest.raises(SystemExit, match="not committed"):
        gv.frozen_plan(f, root=tmp_path)
    git("add", "tries.json")
    with pytest.raises(SystemExit, match="not committed"):
        gv.frozen_plan(f, root=tmp_path)  # staged is not committed
    git("commit", "-qm", "freeze")
    plan, sha, commit = gv.frozen_plan(f, root=tmp_path)
    assert plan["tries"] == [{"name": "a"}] and len(sha) == 64 and len(commit) >= 7
    f.write_text(json.dumps({"tries": [{"name": "b"}]}), encoding="utf-8")
    with pytest.raises(SystemExit, match="not committed"):
        gv.frozen_plan(f, root=tmp_path)  # changed after the commit


def test_freeze_refuses_a_second_time(tmp_path):
    f = tmp_path / "tries.json"
    f.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="frozen"):
        gv.step_freeze(path=f)
    assert f.read_text(encoding="utf-8") == "{}"


# ---------------------------------------------------------------- at most 8 tries, each once

def test_each_try_runs_once_and_never_a_ninth():
    plan = {"tries": [{"name": f"t{i}"} for i in range(8)]}
    log = pd.DataFrame({"try": ["t0", "t3"], "tries_sha256": ["x", "x"]})
    assert [t["name"] for t in gv.todo(plan, log, "x")] == ["t1", "t2", "t4", "t5", "t6", "t7"]
    assert gv.todo(plan, pd.DataFrame({"try": [f"t{i}" for i in range(8)], "tries_sha256": "x"}), "x") == []
    with pytest.raises(SystemExit, match="not in the frozen"):
        gv.todo(plan, pd.DataFrame({"try": ["other"], "tries_sha256": ["x"]}), "x")
    with pytest.raises(SystemExit, match="another tries file"):
        gv.todo(plan, pd.DataFrame({"try": ["t0"], "tries_sha256": ["y"]}), "x")
    with pytest.raises(SystemExit, match="budget is 8"):
        gv.todo({"tries": [{"name": f"t{i}"} for i in range(9)]}, log, "x")


def test_the_final_fit_waits_for_all_8_tries():
    plan = {"tries": [{"name": f"t{i}", "layers": 2, "hidden": 64, "aggr": "mean", "lr": 1e-3} for i in range(8)]}
    row = dict(layers=2, hidden=64, aggr="mean", lr=1e-3, pr_auc=0.4, pr_auc_low=0.3, tries_sha256="x")
    log = pd.DataFrame([{"try": f"t{i}"} | row for i in range(7)])
    with pytest.raises(SystemExit, match="7 of 8"):
        gv.chosen_try(plan, log, "x")
    log = pd.concat([log, pd.DataFrame([{"try": "t7"} | row])], ignore_index=True)
    assert gv.chosen_try(plan, log, "x")["name"] == "t0"


# ---------------------------------------------------------------- every read is logged

def test_log_read_adds_a_numbered_row_inside_the_table(tmp_path):
    f = tmp_path / "log.md"
    f.write_text("# Log\n\n| # | Date | Stage | What | Purpose | Changed? |\n|---|---|---|---|---|---|\n"
                 "| 1 | 2026-12-18 | a | b | c | No |\n\nLast words.\n", encoding="utf-8")
    assert gv.log_read("Day 15, GNN try 1 of 8", "what", "why", "no", path=f) == 2
    lines = f.read_text(encoding="utf-8").splitlines()
    assert lines[5].startswith("| 2 | ") and "GNN try 1 of 8" in lines[5] and lines[-1] == "Last words."
    assert gv.log_read("x", "y", "z", "no", path=f) == 3


def test_every_step_logs_before_it_scores_validation():
    """In the source of each step, log_read comes before the first score_validation."""
    import inspect

    for step in (gv.step_tries, gv.step_final, gv.step_report):
        code = inspect.getsource(step)
        assert 0 < code.index("log_read(") < code.index("score_validation("), step.__name__


# ---------------------------------------------------------------- what reaches the model

@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed (CI)")
def test_validation_graph_scores_every_active_account_without_labels_or_later_transfers():
    """Hubs included (Day 12, 5a: scored and reported like the tree's hubs, never learned from)."""
    start = graph.day_index("2022-09-07") * graph.DAY_MINUTES
    edges = pd.DataFrame({"row_id": range(4), "src": [0, 1, 2, 3], "dst": [1, 2, 3, 0],
                          "t": [start - 3000, start - 2000, start + 1439, start + 1440],  # last one: Sep 8
                          "usd": 10.0, "payment_format": "ACH", "self_transfer": False})
    rows = pd.DataFrame({"node_id": [0, 1, 3, 2], "day": pd.to_datetime(["2022-09-07"] * 3 + ["2022-09-08"])})
    rows = rows.assign(**{c: 1.0 for c in features.FEATURES}, label=1)  # a label column must be ignored
    scaling = {"mean": dict.fromkeys(features.FEATURES, 0.0), "std": dict.fromkeys(features.FEATURES, 1.0)}
    g = gv.validation_graph(edges, rows, scaling, "2022-09-07", n_nodes=5)
    assert g.seed_index.tolist() == [0, 1, 3] and g.y is None
    # the window is Sep 5-7: the first transfer (Sep 4) and the last (Sep 8, 00:00) are outside it
    assert sorted(g.data["account", "sends", "account"].edge_time.tolist()) == [start - 2000, start + 1439]
    assert g.data["account"].x.shape == (5, len(graph.NODE_INPUTS))


def test_scores_keep_their_account_and_day():
    class G:  # a stand-in for a day graph
        def __init__(self, ids, day):
            self.seed_index, self.day = np.array(ids), pd.Timestamp(day)

    got = gv.score_frame([G([1, 5], "2022-09-07"), G([5], "2022-09-08")], [np.array([0.1, 0.5]), np.array([0.9])])
    assert got["node_id"].tolist() == [1, 5, 5] and got["score"].tolist() == [0.1, 0.5, 0.9]
    assert got["day"].dt.day.tolist() == [7, 7, 8]


def test_hard_stops_apply_to_every_try():
    ok = {"pr_auc": 0.40, "pr_auc_new": 0.30}
    gv.check_stops(ok, 0.0036)
    with pytest.raises(SystemExit, match="0.7"):
        gv.check_stops(ok | {"pr_auc": 0.71}, 0.0036)
    with pytest.raises(SystemExit, match="new accounts"):
        gv.check_stops(ok | {"pr_auc_new": 0.41}, 0.0036)


def test_the_script_never_names_the_locked_parts():
    text = (ROOT / "scripts" / "gnn_validation.py").read_text(encoding="utf-8")
    for word in ('"test"', '"stress"', "unlock_reason", "2022-09-09", "2022-09-1"):
        assert word not in text
    assert gv.FIT_DAYS == ("2022-09-03", "2022-09-04", "2022-09-05", "2022-09-06")
    assert gv.SCORE_DAYS == ("2022-09-07", "2022-09-08")


# ---------------------------------------------------------------- the frozen model file

@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed (CI)")
def test_a_saved_model_comes_back_and_a_changed_file_is_refused(tmp_path):
    import torch

    cfg = gnn.with_settings(gnn.load_config(ROOT / "configs" / "gnn.toml"), hidden=16)
    net = gnn.build_model(cfg)
    with torch.no_grad():
        net.inp.weight += 1.0  # different from a fresh network of the same seed
    f = tmp_path / "m.pt"
    sha = gnn.save_model(net, cfg, f)
    again = gnn.load_model(f, cfg, sha)
    for a, b in zip(net.state_dict().values(), again.state_dict().values()):
        assert torch.equal(a, b)
    with pytest.raises(ValueError, match="sha256"):
        gnn.load_model(f, cfg, "0" * 64)
    with pytest.raises(ValueError, match="settings"):
        gnn.load_model(f, gnn.with_settings(cfg, lr=0.5), sha)
