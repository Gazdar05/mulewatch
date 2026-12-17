"""Memory measurement driver: the settings grid, reading child results, and OOM as a result."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import measure_gnn_memory as mm  # noqa: E402


def test_grid_covers_the_approved_settings():
    grid = mm.settings()
    train_full = [s for s in grid if s["mode"] == "full" and s["train"]]
    # learning graph: H 32/64/128 x layers 2/3 x fp32/amp x directions 1/2
    assert len(train_full) == 24
    assert {s["graph"] for s in train_full} == {"sep1-6"}
    assert {s["hidden"] for s in train_full} == {32, 64, 128}
    sampled = [s for s in grid if s["mode"] == "sampled"]
    assert sampled and all(s["train"] and s["graph"] == "sep1-6" for s in sampled)
    scoring = [s for s in grid if not s["train"]]
    assert {s["graph"] for s in scoring} == {"sep1-8", "sep1-10"}


def test_every_setting_has_a_unique_name():
    names = [mm.name(s) for s in mm.settings()]
    assert len(names) == len(set(names))


def test_real_grid_covers_the_approved_settings():
    grid = mm.real_settings()
    assert all(s["source"] == "real" and s["train"] and s["directions"] == 2 for s in grid)
    full = [s for s in grid if s["mode"] == "full"]
    # largest 3-day window (Sep 3) and the growing graph to Sep 6: H 64/128 x layers 2/3 x fp32/amp
    assert {(s["day"], s["window"]) for s in full} == {("2022-09-03", 3), ("2022-09-06", 6)}
    assert len(full) == 16
    sampled = [s for s in grid if s["mode"] == "sampled"]
    assert {tuple(s["fanout"]) for s in sampled} == {(25, 25), (10, 10, 10)}
    assert all(len(s["fanout"]) == s["layers"] for s in sampled)
    names = [mm.name(s) for s in grid]
    assert len(names) == len(set(names)) and all(n.startswith("real-") for n in names)


def test_read_child_ok():
    out = 'noise\nRESULT {"status": "ok", "peak_mib": 1234.5, "seconds": 3.2}\n'
    assert mm.read_child(out, returncode=0) == {"status": "ok", "peak_mib": 1234.5, "seconds": 3.2}


def test_read_child_oom_is_a_result():
    out = 'RESULT {"status": "oom", "peak_mib": 6900.0, "seconds": 1.0}\n'
    assert mm.read_child(out, returncode=0)["status"] == "oom"


def test_read_child_crash_is_recorded_not_raised():
    got = mm.read_child("Traceback ...\nSomeError: boom\n", returncode=1)
    assert got["status"] == "error"
    assert "boom" in got["detail"]


def test_read_child_guard_refusal():
    out = 'RESULT {"status": "gpu_busy", "detail": "only 2000 MiB free"}\n'
    assert mm.read_child(out, returncode=0)["status"] == "gpu_busy"
