"""Day 23: copy the run logs into a local MLflow store and register the three frozen models by sha256.

    python scripts/track_runs.py [--rebuild]

The store is mlruns/store/ (gitignored). docs/results/*.csv stay the official record: the store is a
copy, checked cell by cell after writing. Telemetry is off (mulewatch.tracking). Writes
docs/mlflow_manifest.json. --rebuild deletes only mlruns/store/ (made by this script) first.
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mulewatch import tracking  # noqa: E402


def frozen() -> dict:
    out = {}
    for name, rel in tracking.FROZEN_MODELS.items():
        m = json.loads((ROOT / rel).read_text(encoding="utf-8"))
        out[name] = (ROOT / m["model_file"].split(" ")[0], m["model_sha256"], rel)
    return out


def main(argv=None) -> int:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--rebuild", action="store_true")
    a = args.parse_args(argv)
    store_dir = ROOT / tracking.STORE_DIR
    if store_dir.exists():
        if not a.rebuild:
            sys.exit(f"{store_dir} exists; pass --rebuild to make it again from the CSV files")
        shutil.rmtree(store_dir)
    client = tracking.open_store(store_dir)
    logs, problems = {}, []
    for rel in tracking.RUN_LOGS:
        path = ROOT / rel
        exp = tracking.import_csv(client, path, path.stem)
        found = tracking.round_trip_problems(client, path, exp)
        problems += found
        logs[rel.as_posix()] = {"sha256": tracking.sha256(path), "runs": len(tracking.read_back(client, exp)),
                                "round_trip": "PASS" if not found else "FAIL"}
        print(f"{rel.as_posix():40s} {logs[rel.as_posix()]['runs']:4d} runs  round trip {logs[rel.as_posix()]['round_trip']}")
    models = frozen()
    registry = {}
    for name, (file, sha, manifest) in models.items():
        version = tracking.register(client, name, file, sha, {"manifest": manifest, "frozen": "true"})
        registry[name] = {"version": version, "sha256": sha, "manifest": manifest, "file": file.relative_to(ROOT).as_posix()}
    reg_problems = tracking.registry_problems(client, {n: (f, s) for n, (f, s, _) in models.items()})
    problems += reg_problems
    print("registry:", "PASS" if not reg_problems else reg_problems)
    mlflow = tracking.mlflow_module()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "src", "scripts"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
    man = {"note": tracking.NOTE, "official_record": "docs/results/*.csv; MLflow holds a checked copy",
           "store": tracking.STORE_DIR.as_posix() + "/mlflow.db (gitignored)", "mlflow": mlflow.__version__,
           "telemetry": "off (MLFLOW_DISABLE_TELEMETRY and DO_NOT_TRACK set before import)",
           "run_logs": logs, "runs_total": sum(v["runs"] for v in logs.values()), "registry": registry,
           "all_checks_pass": not problems, "git_commit": commit, "uncommitted_code": dirty}
    (ROOT / "docs" / "mlflow_manifest.json").write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8", newline="\n")
    for p in problems:
        print("PROBLEM:", p)
    print("ALL CHECKS:", "PASS" if not problems else "FAIL")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
