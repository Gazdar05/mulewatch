"""Day 23: export tree v2 to ONNX and check it against LightGBM under docs/onnx_check_rule.json.

    python scripts/export_onnx.py

Refuses unless the rule file is committed and unchanged, validation-use row 33 is logged, and the tree
file matches its frozen sha256. Reads the saved features (Sep 3-8, checksums verified), no labels.
Writes models/tree_v2.onnx (gitignored), docs/onnx_check.json; registers the export in the local MLflow
store as mulewatch-tree-v2-onnx only if the check passes. The tree and its scores never change.
"""

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mulewatch import features, model, onnx_export as ox, tracking  # noqa: E402

OUT = ROOT / "models" / "tree_v2.onnx"


def main() -> int:
    problems = ox.rule_problems(ROOT)
    log = (ROOT / "docs" / "validation_use_log.md").read_text(encoding="utf-8")
    if not re.search(r"^\| 33 \| [^|]+ \| Day 23, ONNX", log, re.M):
        problems.append("validation-use row 33 (Day 23 ONNX) is not logged")
    man = json.loads((ROOT / "docs" / "tree_v2_manifest.json").read_text(encoding="utf-8"))
    tree_file = ROOT / man["model_file"].split(" ")[0]
    if hashlib.sha256(tree_file.read_bytes()).hexdigest() != man["model_sha256"]:
        problems.append("tree v2 file differs from its frozen sha256")
    if problems:
        sys.exit("REFUSED: " + "; ".join(problems))
    rule = ox.load_rule(ROOT)
    columns = model.check_columns(man["columns"])
    booster = lgb.Booster(model_file=str(tree_file))
    rows = pd.concat([features.load_features(p, ROOT / features.DEFAULT_DIR, ROOT / features.DEFAULT_MANIFEST)
                      for p in ("train", "validation")], ignore_index=True)
    X = rows[columns].to_numpy(dtype="float64")
    best = booster.best_iteration or None
    p_lgb = booster.predict(X, num_iteration=best)
    onnx_bytes = ox.convert(booster, len(columns))
    p_onnx = ox.probabilities(onnx_bytes, X)
    result = ox.compare(p_lgb, p_onnx, rule["max_abs_diff"])
    top = {}
    for day, idx in rows.groupby(rows["day"].dt.strftime("%Y-%m-%d")).groups.items():
        idx = np.asarray(list(idx))
        a = set(idx[np.argsort(-p_lgb[idx], kind="stable")[:100]])
        b = set(idx[np.argsort(-p_onnx[idx], kind="stable")[:100]])
        top[day] = len(a & b)
    OUT.write_bytes(onnx_bytes)
    sha = hashlib.sha256(onnx_bytes).hexdigest()
    import onnx, onnxmltools, onnxruntime  # noqa: E401  (versions for the record)
    out = {"rule": ox.RULE_FILE.as_posix(), "model": "tree v2", "tree_sha256": man["model_sha256"],
           "onnx_file": "models/tree_v2.onnx (gitignored)", "onnx_sha256": sha, "opset": ox.OPSET,
           "versions": {"onnx": onnx.__version__, "onnxmltools": onnxmltools.__version__, "onnxruntime": onnxruntime.__version__},
           "rows_per_day": {d: int(n) for d, n in rows["day"].dt.strftime("%Y-%m-%d").value_counts().sort_index().items()},
           **result, "top100_overlap_per_day_reported_not_gated": top,
           "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()}
    if result["verdict"] == "PASS":
        client = tracking.open_store(ROOT / tracking.STORE_DIR)
        out["registered_version"] = tracking.register(client, "mulewatch-tree-v2-onnx", OUT, sha,
                                                      {"converted_from": man["model_sha256"], "check": "PASS", "rule": ox.RULE_FILE.as_posix()})
    (ROOT / "docs" / "onnx_check.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: out[k] for k in ("rows", "max_abs_diff_found", "rows_over_1e-6", "rows_over_tolerance",
                                          "empty_mismatch", "verdict", "top100_overlap_per_day_reported_not_gated")}, indent=1))
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
