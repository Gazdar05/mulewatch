"""Day 23: MLflow records of the run logs and the model registry (src/mulewatch/tracking.py).

MLflow is the `tracking` extra; CI skips this file until the extra is installed there. Telemetry tests
run in a child process with every CI and test marker removed, so MLflow's own "I am in a test" switch
cannot hide a broken switch of ours.
"""

import hashlib
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

if importlib.util.find_spec("mlflow") is None:  # never import mlflow here: only tracking.mlflow_module() may
    pytest.skip("the tracking extra is not installed", allow_module_level=True)

from mulewatch import tracking  # noqa: E402  (does not import mlflow by itself)

ROOT = Path(__file__).resolve().parents[1]
CI_MARKERS = ("PYTEST_CURRENT_TEST", "GITHUB_ACTIONS", "CI", "CIRCLECI", "GITLAB_CI", "JENKINS_URL", "TRAVIS",
              "TF_BUILD", "BITBUCKET_BUILD_NUMBER", "CODEBUILD_BUILD_ARN", "BUILDKITE", "TEAMCITY_VERSION",
              "CLOUD_RUN_EXECUTION", "RUNBOT_HOST_URL", "RUNBOT_BUILD_NAME", "RUNBOT_WORKER_ID",
              "MLFLOW_DISABLE_TELEMETRY", "DO_NOT_TRACK")


def child(code: str, tmp_path: Path) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k not in CI_MARKERS}
    env["PYTHONPATH"] = str(ROOT / "src")
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, cwd=tmp_path, timeout=300)


# ---------- telemetry off before any import

def test_telemetry_is_off_when_mlflow_comes_through_our_module(tmp_path):
    r = child("from mulewatch import tracking\nm = tracking.mlflow_module()\n"
              "from mlflow.telemetry.utils import is_telemetry_disabled\n"
              "import mlflow.telemetry.utils as u\n"
              "assert not u._IS_IN_CI_ENV_OR_TESTING, 'test markers leaked into the child'\n"
              "assert is_telemetry_disabled(), 'telemetry is ON'\nprint('off')", tmp_path)
    assert r.returncode == 0 and "off" in r.stdout, r.stderr + r.stdout


def test_the_child_really_has_telemetry_on_without_our_switch(tmp_path):
    """Proves the test above can fail: plain `import mlflow` in the same child has telemetry on."""
    r = child("import mlflow\nfrom mlflow.telemetry.utils import is_telemetry_disabled\n"
              "print('on' if not is_telemetry_disabled() else 'off')", tmp_path)
    assert r.returncode == 0 and "on" in r.stdout, r.stderr + r.stdout


def test_our_module_refuses_an_mlflow_imported_before_the_switch(tmp_path):
    r = child("import mlflow\nfrom mulewatch import tracking\ntracking.mlflow_module()", tmp_path)
    assert r.returncode != 0 and "TelemetryNotOff" in r.stderr


def test_importing_our_module_does_not_import_mlflow(tmp_path):
    r = child("import sys\nfrom mulewatch import tracking\nassert 'mlflow' not in sys.modules\nprint('ok')", tmp_path)
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr


def test_a_whole_store_build_makes_no_connection_beyond_127_0_0_1(tmp_path):
    code = f"""
import socket
outside = []
real_connect = socket.socket.connect
def guarded(self, address):
    host = address[0] if isinstance(address, tuple) else str(address)
    if host not in ('127.0.0.1', '::1', 'localhost'):
        outside.append(host)
        raise OSError('blocked outside connection to ' + host)
    return real_connect(self, address)
socket.socket.connect = guarded
real_create = socket.create_connection
def guarded_create(address, *a, **k):
    if address[0] not in ('127.0.0.1', '::1', 'localhost'):
        outside.append(address[0])
        raise OSError('blocked outside connection')
    return real_create(address, *a, **k)
socket.create_connection = guarded_create
from pathlib import Path
from mulewatch import tracking
Path('runs.csv').write_text('a,b\\n1,x\\n', encoding='utf-8')
client = tracking.open_store(Path('store'))
tracking.import_csv(client, Path('runs.csv'), 'toy')
f = Path('m.bin'); f.write_bytes(b'toy')
import hashlib
tracking.register(client, 'toy-model', f, hashlib.sha256(b'toy').hexdigest(), {{'manifest': 'none'}})
import time; time.sleep(2)
print('outside:', outside)
assert not outside
"""
    r = child(code, tmp_path)
    assert r.returncode == 0, r.stderr + r.stdout


# ---------- run logs: exact round trip

TOY = ("try,num_leaves,rate,note,flag,empty_col,big\n"
       "1,31,0.123456789012345,first try,True,,1e-12\n"
       "2,63,0.5,\"a, quoted note\",False,7,123456789.25\n")


@pytest.fixture
def store(tmp_path):
    return tracking.open_store(tmp_path / "store")


def test_every_csv_cell_comes_back_exactly(tmp_path, store):
    path = tmp_path / "toy.csv"
    path.write_text(TOY, encoding="utf-8")
    exp = tracking.import_csv(store, path, "toy")
    assert tracking.round_trip_problems(store, path, exp) == []
    runs = tracking.read_back(store, exp)
    assert len(runs) == 2 and runs[0]["rate"] == "0.123456789012345" and runs[1]["note"] == "a, quoted note"
    assert runs[0]["empty_col"] == "" and runs[1]["big"] == "123456789.25"


def test_a_changed_cell_is_caught(tmp_path, store):
    path = tmp_path / "toy.csv"
    path.write_text(TOY, encoding="utf-8")
    exp = tracking.import_csv(store, path, "toy")
    path.write_text(TOY.replace("0.5,", "0.50001,"), encoding="utf-8")
    problems = tracking.round_trip_problems(store, path, exp)
    assert any("file changed" in p for p in problems)  # the hash check
    assert any("row 2 rate" in p and "'0.50001' != '0.5'" in p for p in problems)  # and the cell check, on its own


def test_a_commit_hash_that_reads_as_a_number_stays_text(tmp_path, store):
    path = tmp_path / "commits.csv"
    path.write_text("try,git_commit\n1,7552e57\n2,14e4dc1\n", encoding="utf-8")
    exp = tracking.import_csv(store, path, "commits")
    assert tracking.round_trip_problems(store, path, exp) == []
    runs = store.search_runs([exp])
    assert all("git_commit" not in r.data.metrics for r in runs) and all("try" in r.data.metrics for r in runs)


def test_each_run_carries_its_source_file_hash_and_row(tmp_path, store):
    path = tmp_path / "toy.csv"
    path.write_text(TOY, encoding="utf-8")
    exp = tracking.import_csv(store, path, "toy")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    tags = [r.data.tags for r in store.search_runs([exp], order_by=["attributes.start_time ASC"])]
    assert {t["source_sha256"] for t in tags} == {sha}
    assert sorted(int(t["source_row"]) for t in tags) == [1, 2]


def test_the_run_log_list_is_the_planned_one():
    names = [p.name for p in tracking.RUN_LOGS]
    for planned in ("tuning_log.csv", "holdout.csv", "ablations.csv"):
        assert planned in names
    assert "results.csv" in names and all((ROOT / "docs" / "results" / n).exists() for n in names)


# ---------- registry by sha256

def test_registry_versions_are_checked_against_the_file_and_its_frozen_sha(tmp_path, store):
    f = tmp_path / "model.bin"
    f.write_bytes(b"frozen model")
    sha = hashlib.sha256(b"frozen model").hexdigest()
    tracking.register(store, "toy-model", f, sha, {"manifest": "docs/x.json"})
    assert tracking.registry_problems(store, {"toy-model": (f, sha)}) == []
    assert tracking.registry_problems(store, {"toy-model": (f, "0" * 64)})  # frozen sha differs
    f.write_bytes(b"frozen model, changed")
    assert tracking.registry_problems(store, {"toy-model": (f, sha)})  # file changed


def test_a_registered_sha_tag_that_differs_is_caught_on_its_own(tmp_path, store):
    f = tmp_path / "model.bin"
    f.write_bytes(b"frozen model")
    sha = hashlib.sha256(b"frozen model").hexdigest()
    version = tracking.register(store, "toy-model", f, sha, {})
    store.set_model_version_tag("toy-model", version, "sha256", "0" * 64)  # file and frozen sha still agree
    assert tracking.registry_problems(store, {"toy-model": (f, sha)}) == [
        "toy-model: registered sha256 differs from the frozen one"]


def test_register_refuses_a_file_that_differs_from_its_frozen_sha(tmp_path, store):
    f = tmp_path / "model.bin"
    f.write_bytes(b"x")
    with pytest.raises(tracking.RegistryMismatch):
        tracking.register(store, "toy-model", f, "0" * 64, {})


def test_the_frozen_models_are_the_three_manifests():
    assert set(tracking.FROZEN_MODELS) == {"mulewatch-gnn", "mulewatch-tree-v1", "mulewatch-tree-v2"}
