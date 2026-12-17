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
