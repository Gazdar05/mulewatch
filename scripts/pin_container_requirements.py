"""Write docker/requirements.txt: every package the service container installs, pinned, with PyPI's hashes.

    python scripts/pin_container_requirements.py

Reads the version of each package from this project's .venv (so the container gets exactly what was
tested here) and the sha256 of every published file of that version from pypi.org. The container
installs with --require-hashes and --no-deps, then runs pip check. No torch: the service never loads it.
"""

import importlib.metadata as md
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docker" / "requirements.txt"
CORE = ["duckdb", "numpy", "pandas", "python-dateutil", "tzdata", "lightgbm", "scipy", "narwhals"]
SERVICE = ["fastapi", "uvicorn", "httpx", "starlette", "pydantic", "pydantic-core", "annotated-types", "typing-inspection",
           "anyio", "annotated-doc", "opentelemetry-api", "click", "h11", "httpcore",
           "idna", "certifi", "typing-extensions"]  # the last three were already in .venv on Day 21 (from torch and kaggle)
NEVER = ("torch", "torch_geometric", "pyg_lib", "nvidia")


def hashes(name: str, version: str) -> list[str]:
    req = urllib.request.Request(f"https://pypi.org/pypi/{name}/{version}/json", headers={"User-Agent": "pin-check"})
    files = json.load(urllib.request.urlopen(req, timeout=60))["urls"]
    return sorted(f["digests"]["sha256"] for f in files)


def render(pins: dict[str, tuple[str, list[str]]]) -> str:
    lines = ["# Written by scripts/pin_container_requirements.py from the tested .venv and pypi.org. Do not edit by hand.",
             "# Installed in the container with: pip install --require-hashes --no-deps -r requirements.txt && pip check"]
    for name, (version, digests) in pins.items():
        lines.append(f"{name}=={version} \\")
        lines += [f"    --hash=sha256:{d}" + (" \\" if i < len(digests) - 1 else "") for i, d in enumerate(digests)]
    return "\n".join(lines) + "\n"


def main() -> int:
    pins = {}
    for name in CORE + SERVICE:
        if name.startswith(NEVER):
            raise SystemExit(f"{name} may not enter the container")
        version = md.version(name)
        pins[name] = (version, hashes(name, version))
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(render(pins), encoding="utf-8", newline="\n")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(pins)} packages")
    return 0


if __name__ == "__main__":
    sys.exit(main())
