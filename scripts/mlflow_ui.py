"""Open the local MLflow UI on this computer only: http://127.0.0.1:5000 (Day 23).

    python scripts/mlflow_ui.py [--port 5000]

Telemetry off, host fixed to 127.0.0.1 (no host option), store mlruns/store/mlflow.db. Ctrl+C stops it.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mulewatch import tracking  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--port", type=int, default=5000)
    a = p.parse_args()
    env = dict(os.environ, **tracking.OFF)
    uri = "sqlite:///" + (ROOT / tracking.STORE_DIR / "mlflow.db").as_posix()
    sys.exit(subprocess.call([sys.executable, "-m", "mlflow", "ui", "--backend-store-uri", uri,
                              "--host", "127.0.0.1", "--port", str(a.port)], env=env))
