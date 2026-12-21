"""Run before every push: what CI will do, on this machine (Day 13 lesson).

1. docs/explainer/data.js must be current (rebuild it with scripts/build_explainer.py if not).
2. The whole test suite with torch and torch_geometric hidden, as on CI (CI installs only
   pytest and the base dependencies, not the `gnn` extra).
Exit code 0 only if both pass. Writes nothing.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HIDDEN = ("torch", "torch_geometric", "pyg_lib")
# Makes the hidden packages look NOT INSTALLED, as on CI: Python's path finder no longer finds them, so
# `import torch` raises ModuleNotFoundError, importlib.util.find_spec("torch") is None, and sys.modules has
# no "torch" key. (Until Day 23 this put None into sys.modules, which differs from "not installed": SciPy,
# imported by LightGBM once scikit-learn is present, looks sys.modules["torch"] up and failed on None.)
HIDE = f"""import sys
from importlib.machinery import PathFinder
_HIDDEN = {HIDDEN!r}
class _HidingPathFinder(PathFinder):
    @classmethod
    def find_spec(cls, name, path=None, target=None):
        if name.partition(".")[0] in _HIDDEN:
            return None
        return PathFinder.find_spec(name, path, target)
sys.meta_path[:] = [_HidingPathFinder if f is PathFinder else f for f in sys.meta_path]
"""


def main() -> int:
    py = sys.executable
    first = subprocess.run([py, "-I", str(ROOT / "scripts" / "build_explainer.py"), "--check"], cwd=ROOT)
    if first.returncode:
        print("FAIL: docs/explainer/data.js is stale; run scripts/build_explainer.py and commit it")
        return 1
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "sitecustomize.py").write_text(HIDE, encoding="utf-8")
        env = dict(os.environ, PYTHONPATH=tmp)
        second = subprocess.run([py, "-m", "pytest", "-q", "-p", "no:warnings"], cwd=ROOT, env=env)
    print("PRE-PUSH CHECK PASSED" if second.returncode == 0 else "FAIL: tests without torch")
    return second.returncode


if __name__ == "__main__":
    raise SystemExit(main())
