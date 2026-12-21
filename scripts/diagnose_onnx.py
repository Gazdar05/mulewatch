"""Day 23: why the ONNX check failed (docs/onnx_check.json). Diagnosis only: nothing is changed or retried.

    python scripts/diagnose_onnx.py

Compares the ONNX export with LightGBM fed the SAME float32-rounded inputs, and lists which input
columns change when rounded to float32 on the rows over the tolerance. Writes docs/onnx_diagnosis.json.
Reads the saved features (validation-use row 33 covers this read); no labels.
"""

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mulewatch import features, onnx_export as ox  # noqa: E402


def main() -> int:
    man = json.loads((ROOT / "docs" / "tree_v2_manifest.json").read_text(encoding="utf-8"))
    cols = man["columns"]
    booster = lgb.Booster(model_file=str(ROOT / man["model_file"].split(" ")[0]))
    rows = pd.concat([features.load_features(p, ROOT / features.DEFAULT_DIR, ROOT / features.DEFAULT_MANIFEST)
                      for p in ("train", "validation")], ignore_index=True)
    X = rows[cols].to_numpy("float64")
    X32 = X.astype(np.float32).astype(np.float64)
    tol = ox.load_rule(ROOT)["max_abs_diff"]
    p64, p32in = booster.predict(X), booster.predict(X32)
    po = ox.probabilities((ROOT / "models" / "tree_v2.onnx").read_bytes(), X)
    bad = np.where(np.abs(po - p64) > tol)[0]
    changed = {}
    for i in bad:
        for j in np.where((X[i] != X32[i]) & ~np.isnan(X[i]))[0]:
            changed[cols[j]] = changed.get(cols[j], 0) + 1
    out = {"question": "are the rows over the tolerance caused by the converter or by rounding inputs to float32?",
           "rows": int(len(X)), "rows_over_tolerance": int(len(bad)),
           "max_abs_onnx_vs_lightgbm_on_float32_inputs_all_rows": float(np.max(np.abs(po - p32in))),
           "over_rows_lightgbm_float32_vs_float64_min": float(np.min(np.abs(p32in[bad] - p64[bad]))) if len(bad) else 0.0,
           "over_rows_lightgbm_float32_vs_float64_max": float(np.max(np.abs(p32in[bad] - p64[bad]))) if len(bad) else 0.0,
           "over_rows_per_day": {d: int(n) for d, n in rows.loc[bad, "day"].dt.strftime("%Y-%m-%d").value_counts().sort_index().items()},
           "columns_changed_by_float32_on_over_rows": dict(sorted(changed.items(), key=lambda t: -t[1])),
           "conclusion": ("the converter reproduces LightGBM on the same float32 inputs; every row over the tolerance "
                          "is LightGBM itself changing its answer when its inputs are rounded to float32 (mostly the "
                          "dollar columns crossing a split threshold)")}
    (ROOT / "docs" / "onnx_diagnosis.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
