"""Day 17: the profiling script. Timing itself is measured, not tested; these tests guard what is claimed from it.

Each test was proved by a planted bug that made it fail (docs/gnn_profile.md).
"""

import inspect
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import profile_gnn as pg  # noqa: E402


def test_the_first_epoch_is_the_warm_up_and_never_hides_in_the_usual_time():
    got = pg.epoch_seconds(100.0, [130.0, 140.0, 151.0, 161.0])
    assert got == {"first_epoch_seconds": 30.0, "epoch_seconds": 10.0}
    with pytest.raises(ValueError, match="2 epochs"):
        pg.epoch_seconds(0.0, [5.0])


def test_fits_means_finished_and_not_above_the_line():
    assert pg.fits(6500) and pg.fits(10)
    assert not pg.fits(6501) and not pg.fits(None) and not pg.fits(float("nan"))


def test_a_path_that_does_not_fit_is_written_down_as_such():
    r = pg.row("full", "train", "Sep 3-6", None, accounts=5, transfers=7)
    assert r["fits"] is False and r["peak_mib"] is None and r["epoch_seconds"] is None


def test_only_train_days_and_no_quality_number():
    code = inspect.getsource(pg.profile_path) + inspect.getsource(pg.main)
    assert "load_graphs()" in code and "setup_gpu()" in code
    for word in ("validation", "pr_auc", "holdout_report", "read_edges", "load_features", "unlock"):
        assert word not in code, word


def test_both_paths_are_timed_on_a_toy_graph(monkeypatch):
    """profile_path end to end on the GPU-free toy world of the GNN tests, with the GPU calls replaced."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("pyg_lib")
    import test_gnn_torch as toy

    from mulewatch import gnn, sampling

    real_train, real_score = gnn.train, gnn.score

    def train_on_cpu(g, cfg, epochs, device, log):
        fit = real_train(g, cfg, epochs=epochs, device="cpu", log=log)
        fit.peak_mib = 100.0  # only a GPU reports a peak
        return fit

    monkeypatch.setattr(gnn, "train", train_on_cpu)
    monkeypatch.setattr(gnn, "score", lambda net, g, cfg, device: real_score(net, g, cfg, device="cpu"))
    for name in ("empty_cache", "reset_peak_memory_stats"):
        monkeypatch.setattr(torch.cuda, name, lambda *a: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a: 100 * 2**20)
    graphs = {d: toy.toy_day(d, i) for i, d in enumerate(("2022-09-03", "2022-09-04"), start=1)}
    transfers = sum(g.data[sampling.SENDS].edge_index.shape[1] for g in graphs.values())
    for path in ("sampled", "full"):
        rows = pg.profile_path(path, toy.cfg(), graphs)
        assert [r["what"] for r in rows] == ["train", "score", "score"] and {r["path"] for r in rows} == {path}
        assert rows[0]["epoch_seconds"] is not None and rows[0]["accounts"] == sum(r["accounts"] for r in rows[1:])
        assert all(r["score_seconds"] is not None and r["fits"] for r in rows[1:])
        assert rows[0]["transfers"] == transfers == sum(r["transfers"] for r in rows[1:])  # once each, not per direction
