"""MLflow records of the project's run logs and the model registry (Day 23).

- MLflow is imported ONLY through mlflow_module(), which first switches MLflow's usage telemetry off
  (MLFLOW_DISABLE_TELEMETRY and DO_NOT_TRACK; read in mlflow/telemetry/utils.py). Importing this
  module does not import mlflow.
- The store is a local SQLite file (mlruns/, gitignored). No server, no outside connection.
- The run logs in docs/results/ stay the official record (docs/results/results.csv above all). MLflow
  holds a copy: every CSV row is one run, every cell a parameter written exactly as in the file (so it
  reads back byte-identical), numeric cells also as metrics (for the UI's charts). Each run carries the
  file's sha256 and its row number.
- The registry lists the three frozen models by reference: the version's source is the model file on
  this laptop, tagged with its frozen sha256. Nothing is copied, and every check recomputes the hash.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import sys
import time
from pathlib import Path

OFF = {"MLFLOW_DISABLE_TELEMETRY": "true", "DO_NOT_TRACK": "true"}
RESULTS = Path("docs") / "results"
RUN_LOGS = tuple(RESULTS / name for name in (
    "tuning_log.csv", "holdout.csv", "ablations.csv",  # tree v1 (Day 9), as planned
    "tree_v2_tuning_log.csv", "tree_v2_holdout.csv",  # tree v2 (Day 17b)
    "gnn_runs.csv", "gnn_tuning_log.csv", "gnn_ablations.csv",  # GNN (Days 14-16)
    "results.csv",  # the official record, copied too
))
FROZEN_MODELS = {"mulewatch-gnn": "docs/gnn_manifest.json", "mulewatch-tree-v1": "docs/model_manifest.json",
                 "mulewatch-tree-v2": "docs/tree_v2_manifest.json"}
STORE_DIR = Path("mlruns") / "store"
NOTE = "Evaluated on a public synthetic benchmark (IBM AMLworld HI-Small). Not a real-bank model."


class TelemetryNotOff(RuntimeError):
    """mlflow was imported before the telemetry switch was set."""


class RegistryMismatch(ValueError):
    """A model file differs from its frozen sha256."""


def mlflow_module():
    """The mlflow package, imported only after telemetry is switched off."""
    switch_was_set = all(os.environ.get(k) == v for k, v in OFF.items())
    if "mlflow" in sys.modules and not switch_was_set:
        raise TelemetryNotOff("mlflow was imported before telemetry was switched off; import it only "
                              "through mulewatch.tracking.mlflow_module()")
    os.environ.update(OFF)
    import mlflow
    from mlflow.telemetry.utils import is_telemetry_disabled
    if not is_telemetry_disabled():
        raise TelemetryNotOff("MLflow reports telemetry as on")
    return mlflow


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def open_store(store_dir: Path):
    """An MlflowClient on a local SQLite store in store_dir (created if missing)."""
    mlflow = mlflow_module()
    store_dir = Path(store_dir).resolve()
    store_dir.mkdir(parents=True, exist_ok=True)
    uri = "sqlite:///" + (store_dir / "mlflow.db").as_posix()
    client = mlflow.MlflowClient(tracking_uri=uri, registry_uri=uri)
    client._mulewatch_artifacts = (store_dir / "artifacts").as_uri()
    return client


def _rows(path: Path) -> tuple[list[str], list[dict]]:
    reader = csv.DictReader(io.StringIO(Path(path).read_text(encoding="utf-8")))
    return list(reader.fieldnames or []), list(reader)


def _number(text: str) -> float | None:
    if text.strip().lower() in ("", "true", "false", "nan", "inf", "-inf"):
        return None
    try:
        x = float(text)
    except ValueError:
        return None
    return x if math.isfinite(x) else None


def numeric_columns(columns: list[str], rows: list[dict]) -> set[str]:
    """Columns whose every non-empty cell is a finite number. A column such as git_commit, where a
    hash like 7552e57 reads as a number but others do not, stays text."""
    out = set()
    for c in columns:
        cells = [r[c] for r in rows if r[c] != ""]
        if cells and all(_number(v) is not None for v in cells):
            out.add(c)
    return out


def import_csv(client, path: Path, name: str) -> str:
    """One experiment per file, one run per row. Returns the experiment id."""
    from mlflow.entities import Metric, Param, RunTag

    path = Path(path)
    columns, rows = _rows(path)
    sha = sha256(path)
    exp = client.create_experiment(name, artifact_location=client._mulewatch_artifacts + "/" + name, tags={
        "source_file": path.as_posix().split("/mulewatch/")[-1], "source_sha256": sha,
        "columns": json.dumps(columns), "rows": str(len(rows)), "note": NOTE})
    now = int(time.time() * 1000)
    numeric = numeric_columns(columns, rows)
    for i, row in enumerate(rows, start=1):
        run = client.create_run(exp, tags={"mlflow.runName": f"{name}-{i:03d}", "source_sha256": sha,
                                           "source_row": str(i), "source_file": path.name})
        params = [Param(k, v) for k, v in row.items() if v != ""]
        metrics = [Metric(k, _number(v), now, 0) for k, v in row.items() if k in numeric and v != ""]
        for start in range(0, max(len(params), len(metrics)), 100):  # MLflow batch limits
            client.log_batch(run.info.run_id, metrics=metrics[start:start + 100], params=params[start:start + 100],
                             tags=[RunTag("imported", "true")] if start == 0 else [])
        client.set_terminated(run.info.run_id)
    return exp


def read_back(client, exp: str) -> list[dict]:
    """The rows as stored, in file order; an empty cell comes back as ''."""
    columns = json.loads(client.get_experiment(exp).tags["columns"])
    runs = client.search_runs([exp], max_results=50000)
    runs = sorted(runs, key=lambda r: int(r.data.tags["source_row"]))
    return [{c: r.data.params.get(c, "") for c in columns} for r in runs]


def round_trip_problems(client, path: Path, exp: str) -> list[str]:
    """Differences between the CSV now and the copy in MLflow (cells, metrics, file hash)."""
    found = []
    columns, rows = _rows(path)
    e = client.get_experiment(exp)
    if e.tags.get("source_sha256") != sha256(path):
        found.append(f"{Path(path).name}: file changed since import")
    if json.loads(e.tags["columns"]) != columns:
        found.append(f"{Path(path).name}: columns differ")
    back = read_back(client, exp)
    if len(back) != len(rows):
        found.append(f"{Path(path).name}: {len(rows)} rows, {len(back)} runs")
    runs = sorted(client.search_runs([exp], max_results=50000), key=lambda r: int(r.data.tags["source_row"]))
    numeric = numeric_columns(columns, rows)
    for i, (row, b, r) in enumerate(zip(rows, back, runs), start=1):
        for c in columns:
            if row[c] != b[c]:
                found.append(f"{Path(path).name} row {i} {c}: {row[c]!r} != {b[c]!r}")
            x = _number(row[c]) if c in numeric else None
            if c not in numeric and c in r.data.metrics:
                found.append(f"{Path(path).name} row {i} {c}: text column stored as a metric")
            if x is not None and r.data.metrics.get(c) != x:
                found.append(f"{Path(path).name} row {i} {c}: metric {r.data.metrics.get(c)!r} != {x!r}")
    return found


def register(client, name: str, file: Path, frozen_sha: str, tags: dict) -> str:
    """Register a frozen model by reference; refuses a file that differs from its frozen sha256."""
    from mlflow.exceptions import MlflowException

    file = Path(file).resolve()
    if sha256(file) != frozen_sha:
        raise RegistryMismatch(f"{file.name} differs from its frozen sha256")
    try:
        client.create_registered_model(name, tags={"note": NOTE}, description=NOTE)
    except MlflowException as e:
        if "RESOURCE_ALREADY_EXISTS" not in str(e.error_code):
            raise
    mv = client.create_model_version(name, source=file.as_uri(), tags={"sha256": frozen_sha, **tags},
                                     description=f"Frozen file, sha256 {frozen_sha}. {NOTE}")
    return mv.version


def registry_problems(client, expected: dict) -> list[str]:
    """expected: {registered name: (model file, frozen sha256)}. Checks the newest version of each."""
    found = []
    for name, (file, frozen_sha) in expected.items():
        versions = client.search_model_versions(f"name='{name}'")
        if not versions:
            found.append(f"{name}: not registered")
            continue
        v = max(versions, key=lambda x: int(x.version))
        if v.tags.get("sha256") != frozen_sha:
            found.append(f"{name}: registered sha256 differs from the frozen one")
        if v.source != Path(file).resolve().as_uri():
            found.append(f"{name}: registered source is not {Path(file).name}")
        elif sha256(Path(file)) != frozen_sha:
            found.append(f"{name}: the file now differs from its frozen sha256")
    return found
