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


def main() -> int:
    py = sys.executable
    first = subprocess.run([py, "-I", str(ROOT / "scripts" / "build_explainer.py"), "--check"], cwd=ROOT)
    if first.returncode:
        print("FAIL: docs/explainer/data.js is stale; run scripts/build_explainer.py and commit it")
        return 1
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "sitecustomize.py").write_text(
            "import sys\nsys.modules['torch'] = None\nsys.modules['torch_geometric'] = None\n", encoding="utf-8")
        env = dict(os.environ, PYTHONPATH=tmp)
        second = subprocess.run([py, "-m", "pytest", "-q", "-p", "no:warnings"], cwd=ROOT, env=env)
    print("PRE-PUSH CHECK PASSED" if second.returncode == 0 else "FAIL: tests without torch")
    return second.returncode


if __name__ == "__main__":
    raise SystemExit(main())
