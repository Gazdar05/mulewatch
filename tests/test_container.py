"""Day 22: the container files, the toy folder, the smoke check and CI (no Docker needed to run these)."""

import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

DOCKERFILE = (ROOT / "Dockerfile").read_text(encoding="utf-8")
IGNORE = (ROOT / ".dockerignore").read_text(encoding="utf-8")
REQS = (ROOT / "docker" / "requirements.txt").read_text(encoding="utf-8")
CI = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
NEVER = ("torch", "torch_geometric", "torch-geometric", "pyg_lib", "pyg-lib", "nvidia")


def pins(text):
    return dict(re.findall(r"^([A-Za-z0-9_.-]+)==([^\s\\]+)", text, re.M))


# ---------- the service never needs torch

def test_importing_the_service_and_toy_builder_never_loads_torch():
    code = ("import sys; sys.path.insert(0, 'src'); import mulewatch.service, mulewatch.toy_root; "
            "bad = [m for m, mod in sys.modules.items() if mod is not None and m.split('.')[0] in ('torch', 'torch_geometric', 'pyg_lib')]; "
            "sys.exit(f'loaded {bad}' if bad else 0)")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr + r.stdout


# ---------- requirements: exact pins with hashes, no torch, the service pins of pyproject

def test_container_requirements_are_exact_hashed_and_torch_free():
    import pin_container_requirements as pcr
    p = pins(REQS)
    assert list(p) == pcr.CORE + pcr.SERVICE
    assert not [n for n in p if n.lower().startswith(NEVER)]
    blocks = re.split(r"\n(?=[A-Za-z])", REQS.split("\n", 2)[2].strip())
    assert len(blocks) == len(p) and all("--hash=sha256:" in b for b in blocks)
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    for name in ("fastapi", "uvicorn", "httpx"):
        assert f'"{name}=={p[name]}"' in pyproject, name


# ---------- Dockerfile and .dockerignore

def test_dockerfile_pins_the_base_image_by_digest_and_runs_as_a_plain_user():
    froms = re.findall(r"^FROM\s+(\S+)", DOCKERFILE, re.M)
    assert len(froms) == 1 and re.fullmatch(r"python:3\.12\.\d+-slim-\w+@sha256:[0-9a-f]{64}", froms[0])
    assert re.search(r"^USER\s+(?!root\b|0\b)\w+", DOCKERFILE, re.M)
    assert "--require-hashes --no-deps" in DOCKERFILE and "pip check" in DOCKERFILE


def test_dockerfile_never_copies_data_models_or_docs_and_listens_on_loopback_only():
    copies = " ".join(re.findall(r"^COPY\s+(.+)$", DOCKERFILE, re.M))
    for banned in ("data", "models", "docs", "notebooks", ".venv", " . "):
        assert not re.search(rf"(^|\s){re.escape(banned.strip())}(/|\s|$)", copies), banned
    code = "\n".join(l for l in DOCKERFILE.splitlines() if not l.lstrip().startswith("#"))
    assert not re.search(r"^EXPOSE", code, re.M) and "0.0.0.0" not in code
    assert '"--root", "/mulewatch-root"' in code and "--host" not in code


def test_dockerignore_is_an_allow_list_that_never_lets_data_in():
    lines = [l.strip() for l in IGNORE.splitlines() if l.strip() and not l.startswith("#")]
    assert lines[0] == "*"
    allowed = [l[1:] for l in lines if l.startswith("!")]
    assert not [a for a in allowed if a.split("/")[0] in ("data", "models", "docs", "notebooks", ".venv")]
    for needed in re.findall(r"^COPY\s+(.+)\s+\S+$", DOCKERFILE, re.M):
        for src in needed.split():
            assert any(src == a or src.startswith(a) for a in allowed), src


# ---------- the toy folder

@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    pytest.importorskip("fastapi")
    from mulewatch import toy_root
    return toy_root.build(tmp_path_factory.mktemp("toy") / "root")


def test_the_toy_folder_passes_every_start_up_check_and_says_it_is_toy(toy):
    from fastapi.testclient import TestClient
    from mulewatch import service as sv
    c = TestClient(sv.create_app(sv.load_store(toy)))
    h = c.get("/health").json()
    assert h["toy"] is True and h["status"] == "ok"
    assert c.get("/alerts?day=2022-09-07&k=5").json()["returned"] >= 5
    assert c.get("/alerts?day=2022-09-09&k=5").status_code == 422
    for m in ("gnn_manifest", "model_manifest", "tree_v2_manifest", "score_store_manifest", "feature_manifest", "graph_manifest"):
        assert json.loads((toy / "docs" / f"{m}.json").read_text())["toy"] is True, m


def test_the_real_service_reports_not_toy():
    from mulewatch import service as sv
    store = sv.Store(scores=None, features=None, edges=None, booster=None, columns=[], info={"toy": False})
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    assert TestClient(sv.create_app(store)).get("/health").json()["toy"] is False


def test_the_toy_builder_refuses_a_folder_that_is_not_empty(tmp_path):
    from mulewatch import toy_root
    (tmp_path / "keep.txt").write_text("x")
    with pytest.raises(FileExistsError):
        toy_root.build(tmp_path)


@pytest.mark.parametrize("which", ["model", "scores", "features", "edges"])
def test_a_changed_toy_file_stops_the_service(tmp_path, which):
    pytest.importorskip("fastapi")
    from mulewatch import db, features, score_store as ss, service as sv, toy_root
    root = toy_root.build(tmp_path / "root")
    if which == "model":
        with open(root / "models" / "toy_tree_v1.bin", "ab") as f:
            f.write(b"!")
    else:
        rel = {"scores": ss.STORE_FILE, "features": "data/features/validation.parquet", "edges": "data/graph/edges_train.parquet"}[which]
        frame = db.open_parquet({"t": root / rel}).execute("SELECT * FROM t").df()
        col = {"scores": "score_tree_v1", "features": features.FEATURES[0], "edges": "usd"}[which]
        frame.loc[frame.index[0], col] = 12345.0
        toy_root._write(frame, root / rel)
    with pytest.raises((ss.StoreMismatch, features.FeatureMismatch)):
        sv.load_store(root)


# ---------- the smoke check's socket rule

HEADER = "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n"


def row(addr, port, state="0A"):
    return f"   0: {addr}:{port:04X} 00000000:0000 {state} 00000000:00000000 00:00000000 00000000 10001 0 1\n"


def test_smoke_check_accepts_only_a_loopback_listener_on_the_port():
    import container_smoke as cs
    assert cs.socket_problems([HEADER + row("0100007F", 8000)], 8000) == []
    assert cs.socket_problems([HEADER + row("00000000", 8000)], 8000)  # 0.0.0.0
    assert cs.socket_problems([HEADER + row("0100007F", 8000) + row("0100007F", 9000)], 8000)  # a second listener
    assert cs.socket_problems([HEADER + row("0100007F", 8000, "01")], 8000)  # connected, not listening
    assert cs.socket_problems([HEADER], 8000)  # nothing listens
    six = "  sl  local_address\n   0: 00000000000000000000000000000000:1F40 00000000000000000000000000000000:0000 0A 0\n"
    assert cs.socket_problems([HEADER + row("0100007F", 8000), six], 8000)  # IPv6 any-address


# ---------- CI: service, tracking and investigator extras, container job, and a separate GNN job

def ci_job(name: str) -> str:
    """The text of one job, without comments."""
    jobs = re.split(r"(?m)^  (?=\w+:$)", CI.split("\njobs:\n")[1])
    return re.sub(r"#.*", "", next(j for j in jobs if j.startswith(f"{name}:")))


def test_the_gnn_tests_run_in_their_own_ci_job_on_the_processor():
    # Zayyan's go-ahead of 2026-12-23; until then torch was not in CI and a broken GNN showed only on the laptop
    job = ci_job("gnn")
    wanted = {d.split("==")[0]: d for d in tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]["gnn"]}
    for package in ("torch", "torch_geometric", "pyg_lib"):
        assert f"pip install {wanted[package]}" in job, package  # the same versions as on the laptop
        assert f"'{package}'" in job, package  # the step that fails if the tests would only skip
    assert "whl/cpu" in job and "+cpu.html" in job
    needs = {f.name for f in (ROOT / "tests").glob("test_*.py") if f.name != Path(__file__).name
             and re.search(r"""(find_spec|importorskip)\(["']torch["']\)""", f.read_text(encoding="utf-8"))}
    assert len(needs) >= 11 and not {n for n in needs if f"tests/{n}" not in job}


def test_ci_installs_the_approved_extras_checks_torch_is_absent_and_builds_the_container():
    # tracking and investigator extras added to CI with Zayyan's approval of 2026-12-22
    assert 'pip install -e ".[service,tracking,investigator]"' in ci_job("test")
    for name in ("test", "container"):  # torch stays out of these two: the service must work without it
        assert "gnn" not in ci_job(name) and "pip install torch" not in ci_job(name), name
    assert "find_spec('torch')" in ci_job("test")
    for module in ("fastapi", "mlflow", "onnxruntime", "onnxmltools", "langgraph", "ollama"):
        assert f"'{module}'" in CI, module  # the step that fails if an extra's tests would only skip
    assert "ollama serve" not in CI and "ollama pull" not in CI  # no Ollama, no model in CI
    for step in ("docker build", "make_toy_root.py", ":/mulewatch-root:ro", "container_smoke.py", "--max-time"):
        assert step in CI, step
    assert "needs: test" in CI


def test_the_ci_file_is_valid_yaml_that_github_can_read():
    # 2026-12-22: an unquoted "missing: " in a run line made GitHub reject the whole file (no jobs ran)
    yaml = pytest.importorskip("yaml")
    jobs = yaml.safe_load(CI)["jobs"]
    assert set(jobs) == {"test", "gnn", "container"}
    assert all(isinstance(step.get("run", ""), str) for job in jobs.values() for step in job["steps"])


def test_the_start_script_reads_the_folder_given_by_root(tmp_path):
    pytest.importorskip("fastapi")
    empty = tmp_path / "empty_root_for_test"
    empty.mkdir()
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "serve.py"), "--port", "8799", "--root", str(empty)],
                       capture_output=True, text=True, timeout=90)
    assert r.returncode != 0 and "empty_root_for_test" in r.stderr
