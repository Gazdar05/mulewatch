"""Day 24: why some columns drift (docs/drift_report.json). Diagnosis only: the rule and labels do not change.

    python scripts/diagnose_drift.py

Hypothesis tested: the flagged columns look back over D-2 and D-1, and Sep 3-4 2022 are a Saturday and a
Sunday with fewer active accounts, so how far a training day's look-back reaches into the weekend should
predict its drift against Sep 7-8 (whose look-back holds no weekend day). Computes PSI and KS per training
day against Sep 7-8 pooled. Refuses unless validation-use row 35 is logged. No labels, no scores.
Writes docs/results/drift_by_day.csv and docs/drift_diagnosis.json.
"""

import json
import re
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from mulewatch import drift, features  # noqa: E402
import drift_check as dc  # noqa: E402

TRAIN_DAYS = ("2022-09-03", "2022-09-04", "2022-09-05", "2022-09-06")


def weekend_days_in_lookback(day: str) -> int:
    d = date.fromisoformat(day)
    return sum((d - timedelta(days=k)).weekday() >= 5 for k in (1, 2))


def main() -> int:
    problems = dc.refusals()
    log = (ROOT / "docs" / "validation_use_log.md").read_text(encoding="utf-8")
    if not re.search(r"^\| 35 \| [^|]+ \| Day 24, drift diagnosis", log, re.M):
        problems.append("validation-use row 35 (Day 24 drift diagnosis) is not logged")
    if problems:
        sys.exit("REFUSED: " + "; ".join(problems))
    report = json.loads((ROOT / "docs" / "drift_report.json").read_text(encoding="utf-8"))
    main_view = report["views"]["train Sep 3-6 vs validation Sep 7-8"]
    flagged = sorted(set(main_view["moderate_or_large"]) | set(main_view["ks_notable_columns"]),
                     key=list(features.FEATURES).index)
    load = lambda p: features.load_features(p, ROOT / features.DEFAULT_DIR, ROOT / features.DEFAULT_MANIFEST)
    train, val = load("train"), load("validation")
    rows = []
    for day in TRAIN_DAYS:
        t = drift.drift_table(dc.days(train, day), val, list(features.FEATURES))
        t.insert(0, "day", day)
        t.insert(1, "weekday", date.fromisoformat(day).strftime("%A"))
        t.insert(2, "weekend_days_in_lookback", weekend_days_in_lookback(day))
        t.insert(3, "flagged_in_main_view", t.column.isin(flagged))
        rows.append(t)
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(ROOT / "docs" / "results" / "drift_by_day.csv", index=False, float_format="%.6g", lineterminator="\n")
    per_day = {}
    for day in TRAIN_DAYS:
        d = out[out.day == day]
        f = d[d.flagged_in_main_view]
        per_day[day] = {"weekday": d.weekday.iloc[0], "weekend_days_in_lookback": int(d.weekend_days_in_lookback.iloc[0]),
                        "active_account_days": int(d.rows_reference.iloc[0]),
                        "flagged_columns_mean_psi": float(f.psi.mean()), "flagged_columns_max_psi": float(f.psi.max()),
                        "other_columns_mean_psi": float(d[~d.flagged_in_main_view].psi.mean()),
                        "columns_moderate_or_large": int((d.psi_label != "small").sum())}
    diag = {"question": "does the drift of the flagged columns follow the weekend inside their look-back window?",
            "flagged_columns": flagged, "validation_lookback_weekend_days": {d: weekend_days_in_lookback(d) for d in ("2022-09-07", "2022-09-08")},
            "per_training_day": per_day, "table": "docs/results/drift_by_day.csv"}
    (ROOT / "docs" / "drift_diagnosis.json").write_text(json.dumps(diag, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(diag, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
