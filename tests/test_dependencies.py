"""Every package the code imports is declared in pyproject.toml, and CI installs what its tests need."""

import ast
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BROUGHT_BY = {"starlette": "fastapi", "pydantic": "fastapi", "skl2onnx": "onnxmltools", "scipy": "lightgbm"}


def declared() -> set[str]:
    p = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    wanted = [*p["dependencies"], *(x for extra in p["optional-dependencies"].values() for x in extra)]
    return {re.match(r"[A-Za-z0-9_.-]+", x).group(0).replace("-", "_").lower() for x in wanted}


def imported() -> dict[str, set[str]]:
    own = {f.stem for d in ("scripts", "tests") for f in (ROOT / d).glob("*.py")} | {"mulewatch"}
    out: dict[str, set[str]] = {}
    for f in [*(ROOT / "src").rglob("*.py"), *(ROOT / "scripts").glob("*.py"), *(ROOT / "tests").glob("*.py")]:
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            names = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module] if isinstance(n, ast.ImportFrom) and n.module and not n.level else []
            for m in (x.split(".")[0] for x in names):
                if m not in sys.stdlib_module_names and m not in own:
                    out.setdefault(m, set()).add(f.name)
    return out


def test_every_imported_package_is_declared():
    have = declared()
    missing = {m: sorted(f) for m, f in imported().items() if m.lower() not in have and BROUGHT_BY.get(m, "?") not in have}
    assert not missing


def test_ci_installs_what_the_guard_tests_need():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert re.search(r"pip install pytest \"?psutil==", ci)
