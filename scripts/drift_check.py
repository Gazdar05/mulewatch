"""Day 24: in-house drift check (PSI and KS) of the 40 inputs, training days against validation days.

    python scripts/drift_check.py

Refuses unless docs/drift_rule.json is committed and unchanged, validation-use row 34 is logged and the
unlock log still holds its 2 lines. Reads the saved train (Sep 3-6) and validation (Sep 7-8) features
and the saved score store (checksums verified); no labels, no closed day. Writes docs/results/drift.csv
and docs/drift_report.json. Re-runnable; no scheduler. Nothing is retrained or changed.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from mulewatch import drift, features, score_store as ss  # noqa: E402
import check_protected as cp  # noqa: E402

COLUMNS = list(features.FEATURES)
PLANTED_COLUMN = COLUMNS[0]  # the rule's self-check shifts one column; the first approved column, fixed here
OUT_CSV = ROOT / "docs" / "results" / "drift.csv"
OUT_JSON = ROOT / "docs" / "drift_report.json"


def refusals() -> list[str]:
    problems = drift.rule_problems(ROOT)
    log = (ROOT / "docs" / "validation_use_log.md").read_text(encoding="utf-8")
    if not re.search(r"^\| 34 \| [^|]+ \| Day 24, drift", log, re.M):
        problems.append("validation-use row 34 (Day 24 drift) is not logged")
    problems += cp.unlock_log_problems((ROOT / "docs" / "test_unlock_log.md").read_text(encoding="utf-8"))
    return problems


def days(frame, *wanted):
    keep = frame["day"].dt.strftime("%Y-%m-%d").isin(wanted)
    return frame[keep]


def summary(t: pd.DataFrame) -> dict:
    return {"columns": int(len(t)),
            "psi_labels": {k: int(v) for k, v in t.psi_label.value_counts().items()},
            "ks_notable": int((t.ks_label == "notable").sum()),
            "largest_psi": {"column": t.loc[t.psi.idxmax(), "column"], "psi": float(t.psi.max())},
            "largest_ks_d": {"column": t.loc[t.ks_d.idxmax(), "column"], "ks_d": float(t.ks_d.max())},
            "moderate_or_large": t.loc[t.psi_label != "small", "column"].tolist(),
            "ks_notable_columns": t.loc[t.ks_label == "notable", "column"].tolist()}


def main() -> int:
    problems = refusals()
    if problems:
        sys.exit("REFUSED: " + "; ".join(problems))
    load = lambda p: features.load_features(p, ROOT / features.DEFAULT_DIR, ROOT / features.DEFAULT_MANIFEST)
    train, val = load("train"), load("validation")
    train_days = sorted(train["day"].dt.strftime("%Y-%m-%d").unique())
    val_days = sorted(val["day"].dt.strftime("%Y-%m-%d").unique())
    if train_days != ["2022-09-03", "2022-09-04", "2022-09-05", "2022-09-06"] or val_days != ["2022-09-07", "2022-09-08"]:
        sys.exit(f"REFUSED: unexpected days {train_days} {val_days}")

    # self-checks first (rule: self_checks_before_reporting)
    same = drift.drift_table(train, train, COLUMNS)
    planted = val.copy()
    planted[PLANTED_COLUMN] = planted[PLANTED_COLUMN] + float(np.nanstd(train[PLANTED_COLUMN].to_numpy(float)))
    p = drift.drift_table(train, planted, [PLANTED_COLUMN]).iloc[0]
    checks = {"reference_against_itself_all_zero": bool((same.psi == 0).all() and (same.ks_d == 0).all()),
              "planted_column": PLANTED_COLUMN, "planted_psi": float(p.psi), "planted_ks_d": float(p.ks_d),
              "planted_flagged": bool(p.psi_label == "large" and p.ks_label == "notable")}
    if not (checks["reference_against_itself_all_zero"] and checks["planted_flagged"]):
        sys.exit(f"SELF-CHECK FAILED, nothing reported: {checks}")

    views = {"train Sep 3-6 vs validation Sep 7-8": (train, val),
             "train Sep 3-6 vs Sep 7": (train, days(val, "2022-09-07")),
             "train Sep 3-6 vs Sep 8": (train, days(val, "2022-09-08")),
             "weekdays Sep 5-6 vs Sep 7-8": (days(train, "2022-09-05", "2022-09-06"), val)}
    tables = []
    for view, (ref, cmp_) in views.items():
        t = drift.drift_table(ref, cmp_, COLUMNS)
        t.insert(0, "view", view)
        tables.append(t)
    store = ss.load(ROOT / ss.STORE_FILE, ROOT / "docs" / "score_store_manifest.json")
    s_ref, s_cmp = store[store["sample"] == "in-sample"], store[store["sample"] == "validation"]
    t = drift.drift_table(s_ref, s_cmp, ["score_gnn", "score_tree_v2"])  # the rule names these two
    t.insert(0, "view", "model scores, Sep 3-6 (IN-SAMPLE) vs Sep 7-8, reported only")
    tables.append(t)
    out = pd.concat(tables, ignore_index=True)
    out.to_csv(OUT_CSV, index=False, float_format="%.6g", lineterminator="\n")

    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "src", "scripts"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
    report = {"rule": drift.RULE_FILE.as_posix(), "self_checks": checks,
              "rows": {"train Sep 3-6": int(len(train)), "validation Sep 7-8": int(len(val))},
              "views": {v: summary(out[out.view == v]) for v in out.view.unique()},
              "table": OUT_CSV.relative_to(ROOT).as_posix(), "git_commit": commit, "uncommitted_code": dirty}
    OUT_JSON.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
