"""Tree v2 exported to ONNX for the later browser demo (Day 23), checked against LightGBM.

The pass rule (docs/onnx_check_rule.json) was committed before any real comparison and must be unchanged
since its commit. The tree itself is never changed: the export is a copy in another format.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

RULE_FILE = Path("docs") / "onnx_check_rule.json"
INPUT = "input"
OPSET = 15  # the highest ONNX opset onnxmltools 1.17 converts to (it refuses 17); onnxruntime 1.32 runs it


def convert(booster, n_features: int) -> bytes:
    """ONNX bytes of a LightGBM binary Booster; one float32 input of n_features columns, no ZipMap."""
    import onnxmltools
    from onnxmltools.convert.common.data_types import FloatTensorType

    model = onnxmltools.convert_lightgbm(booster, name="mulewatch_tree_v2", zipmap=False, target_opset=OPSET,
                                         initial_types=[(INPUT, FloatTensorType([None, n_features]))])
    return model.SerializeToString()


def probabilities(model: bytes, X: np.ndarray) -> np.ndarray:
    """Probability of the positive class from ONNX Runtime (CPU), inputs cast to float32."""
    import onnxruntime as ort

    session = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    outputs = session.run(None, {INPUT: np.asarray(X, dtype=np.float32)})
    probs = next(o for o in outputs if getattr(o, "ndim", 0) == 2 and o.shape[1] == 2)
    return probs[:, 1].astype(np.float64)


def compare(p_ref: np.ndarray, p_onnx: np.ndarray, max_abs_diff: float) -> dict:
    p_ref, p_onnx = np.asarray(p_ref, dtype=float), np.asarray(p_onnx, dtype=float)
    both_empty = np.isnan(p_ref) & np.isnan(p_onnx)
    empty_mismatch = int((np.isnan(p_ref) != np.isnan(p_onnx)).sum())
    diff = np.abs(p_onnx - p_ref)
    diff = np.where(both_empty, 0.0, np.where(np.isnan(diff), np.inf, diff))  # one-sided empty = infinitely far
    over = int((diff > max_abs_diff).sum())
    return {"rows": int(len(p_ref)), "max_abs_diff_found": float(diff.max()) if len(diff) else 0.0,
            "rows_over_1e-6": int((diff > 1e-6).sum()), "rows_over_tolerance": over,
            "empty_mismatch": empty_mismatch, "tolerance": max_abs_diff,
            "verdict": "PASS" if over == 0 and empty_mismatch == 0 else "FAIL"}


def rule_text_problems(committed: str | None, now: str) -> list[str]:
    if committed is None:
        return [f"{RULE_FILE} is not committed"]
    if committed.replace("\r\n", "\n") != now.replace("\r\n", "\n"):
        return [f"{RULE_FILE} differs from its committed version"]
    return []


def rule_problems(root: Path) -> list[str]:
    root = Path(root)
    r = subprocess.run(["git", "show", f"HEAD:{RULE_FILE.as_posix()}"], cwd=root, capture_output=True, text=True)
    committed = r.stdout if r.returncode == 0 else None
    return rule_text_problems(committed, (root / RULE_FILE).read_text(encoding="utf-8"))


def load_rule(root: Path) -> dict:
    return json.loads((Path(root) / RULE_FILE).read_text(encoding="utf-8"))
