"""Every package the code imports is declared in pyproject.toml, and CI installs what its tests need."""

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BROUGHT_BY = {"starlette": "fastapi", "pydantic": "fastapi", "scipy": "lightgbm"}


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


def test_onnx_is_gone_but_its_failed_result_stays():
    """Removed 2026-12-24 with Zayyan's yes: the export failed its own check and nothing used it."""
    onnx = re.compile("onnx", re.I)
    assert not [x for x in declared() if onnx.search(x)] and not [m for m in imported() if onnx.search(m)]
    assert not onnx.search((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    result = json.loads((ROOT / "docs" / "onnx_check.json").read_text(encoding="utf-8"))
    assert result["verdict"].upper().startswith("FAIL") and (ROOT / "docs" / "onnx_check_rule.json").exists()


def test_ci_installs_what_the_guard_tests_need():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert re.search(r"pip install pytest \"?psutil==", ci)


def test_the_service_starts_from_only_the_files_the_image_copies(tmp_path):
    """The image holds what the Dockerfile copies and nothing else. A file read from docs/ was missing there once: everything
    passed on the laptop and the container died at the start."""
    root = Path(__file__).resolve().parents[1]
    for line in (root / "Dockerfile").read_text(encoding="utf-8").splitlines():
        if not line.startswith("COPY "):
            continue
        *sources, target = line.split()[1:]
        for s in sources:
            to = tmp_path / target / ("" if (root / s).is_dir() else Path(s).name) if target.endswith("/") else tmp_path / target
            to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(root / s, to, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__")) if (root / s).is_dir() else shutil.copy(root / s, to)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"PYTHONPATH": str(tmp_path / "src")}
    code = "import serve, mulewatch; print(mulewatch.__file__ or list(mulewatch.__path__))"
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path / "scripts", env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-600:]
    assert str(tmp_path) in out.stdout.replace("\\\\", "\\")  # the copy was used, not the installed package


def test_the_code_carries_the_committed_guardrail_rules_unchanged():
    copy, frozen = (ROOT / d / "guardrail_rules.json" for d in ("src/mulewatch/investigator", "docs"))
    assert copy.read_bytes().replace(b"\r\n", b"\n") == frozen.read_bytes().replace(b"\r\n", b"\n")
