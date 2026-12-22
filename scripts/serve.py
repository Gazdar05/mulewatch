"""Start the local scoring service (Day 21) on this computer only: http://127.0.0.1:<port>.

    python scripts/serve.py --port 8000 [--root FOLDER]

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
from mulewatch.investigator import v2  # noqa: E402


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8000, help="port on 127.0.0.1 (default 8000)")
    parser.add_argument("--root", type=Path, default=ROOT,
                        help="folder holding docs/, models/ and data/ (default: this repository; in the container: the mounted folder)")
    args = parser.parse_args(argv)
    print(f"checking the saved files in {args.root} ...", flush=True)
    store = service.load_store(args.root)
    app = v2.add_ask(service.create_app(store), store)
    print(f"serving on http://{service.APP_HOST}:{args.port} (Sep 3-8 only; Ctrl+C stops it)", flush=True)
    service.run(app, port=args.port)


if __name__ == "__main__":
    main()
