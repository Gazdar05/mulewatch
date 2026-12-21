"""Start the local scoring service (Day 21) on this computer only: http://127.0.0.1:<port>.

    python scripts/serve.py --port 8000

There is deliberately no host option: the service listens on 127.0.0.1 and refuses anything else
(src/mulewatch/service.py). Start-up checks every saved file against its manifest first and stops
on any difference. Serves Sep 3-8 only; Sep 3-6 answers carry the in-sample warning.
Needs the `service` extra (pip install -e ".[service]").
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mulewatch import service  # noqa: E402


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8000, help="port on 127.0.0.1 (default 8000)")
    args = parser.parse_args(argv)
    print("checking the saved files ...", flush=True)
    app = service.create_app(service.load_store(ROOT))
    print(f"serving on http://{service.APP_HOST}:{args.port} (Sep 3-8 only; Ctrl+C stops it)", flush=True)
    service.run(app, port=args.port)


if __name__ == "__main__":
    main()
