"""The pre-push check hides torch the way CI lacks it (fixed 2026-12-22)."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import prepush_check  # noqa: E402

PROBE = """
import importlib.util, sys
for name in ("torch", "torch_geometric", "pyg_lib", "torch.nn"):
    try:
        found = importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        found = False
    assert not found, f"{name} is still findable"
    try:
        __import__(name)
        raise SystemExit(f"{name} imported")
    except ModuleNotFoundError:
        pass
assert not [m for m in sys.modules if m.partition(".")[0] in ("torch", "torch_geometric", "pyg_lib")], "a placeholder entry"
import numpy, lightgbm, scipy.stats  # the rest still imports
print("hidden like CI")
"""


def run_hidden(tmp_path, hide_text):
    (tmp_path / "sitecustomize.py").write_text(hide_text, encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=str(tmp_path))
    return subprocess.run([sys.executable, "-c", PROBE], env=env, capture_output=True, text=True, cwd=ROOT)


def test_hidden_packages_look_not_installed_and_everything_else_imports(tmp_path):
    r = run_hidden(tmp_path, prepush_check.HIDE)
    assert r.returncode == 0 and "hidden like CI" in r.stdout, r.stderr + r.stdout


def test_the_old_placeholder_way_is_not_like_ci(tmp_path):
    r = run_hidden(tmp_path, "import sys\nsys.modules['torch'] = None\nsys.modules['torch_geometric'] = None\n")
    assert r.returncode != 0
