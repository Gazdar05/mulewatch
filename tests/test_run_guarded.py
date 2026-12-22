"""The runner for long steps (scripts/run_guarded.py)."""

import importlib.util
import sys
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("run_guarded", Path(__file__).resolve().parents[1] / "scripts" / "run_guarded.py")
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


def test_one_bad_moment_does_not_stop_a_run_but_a_lasting_one_does():
    ok, low, big = (3000, 6000), (100, 6000), (3000, 20000)
    assert guard.too_low([low] * 3) == "" and guard.too_low([low, low, low, ok]) == ""
    assert "free" in guard.too_low([ok, low, low, low, low])
    assert "holds" in guard.too_low([big] * 4)


@pytest.fixture
def quick(monkeypatch):
    pytest.importorskip("psutil")
    monkeypatch.setattr(guard, "EVERY", 0.2)


def test_steps_run_in_order_and_a_failed_one_stops_the_rest(tmp_path, quick):
    (tmp_path / "a.py").write_text("print('first')")
    (tmp_path / "b.py").write_text("import sys; print('second'); sys.exit(7)")
    a, b = (f"'{(tmp_path / n).as_posix()}'" for n in ("a.py", "b.py"))
    log = tmp_path / "log"
    assert guard.run(log, [a, b, a]) == 7
    text = log.read_text()
    assert text.count("first") == 1 and "second" in text and "FAILED" in Path(f"{log}.state").read_text()
    assert guard.run(log, [a]) == 0 and "ALL DONE" in Path(f"{log}.state").read_text()


def test_low_memory_stops_the_step_and_says_so(tmp_path, quick, monkeypatch):
    monkeypatch.setattr(guard, "MAX_OWN_MIB", 0)
    (tmp_path / "long.py").write_text("import time; time.sleep(60)")
    log = tmp_path / "log"
    assert guard.run(log, [f"'{(tmp_path / 'long.py').as_posix()}'"]) == 3
    assert "STOPPED" in Path(f"{log}.state").read_text()
