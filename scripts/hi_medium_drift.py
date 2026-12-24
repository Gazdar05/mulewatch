"""HI-Medium: do the inputs of the set-up days (Sep 9-11) look like the learning days (Sep 3-8)? No labels are read.

  python scripts/hi_medium_drift.py           writes docs/results/hi_medium_drift.csv
  python scripts/hi_medium_drift.py alerts    alert counts and score shift per day, Fridays only with Fridays -> hi_medium_alert_drift.csv
Same method and labels as docs/drift_rule.json (PSI and KS), one column at a time. Reporting only: no model, column or
cut-off changes. Weekdays and weekends are also compared with their own kind, because banks are quieter at weekends.
"""

import sys

import numpy as np
import pandas as pd

import hi_medium_trees as hm
from mulewatch import drift

OUT = hm.RES / "hi_medium_drift.csv"
WEEKEND, WEEKDAYS = ["2022-09-03", "2022-09-04"], ["2022-09-05", "2022-09-06", "2022-09-07", "2022-09-08"]
VIEWS = {"all learning days against all set-up days": (WEEKEND + WEEKDAYS, ["2022-09-09", "2022-09-10", "2022-09-11"]),
         "weekdays against Friday Sep 9": (WEEKDAYS, ["2022-09-09"]),
         "weekend against weekend Sep 10-11": (WEEKEND, ["2022-09-10", "2022-09-11"])}


def self_check(values: np.ndarray, column: str) -> None:
    """The reference against itself is 0, and a shift by one standard deviation is seen."""
    ref = pd.DataFrame({column: values})
    same = drift.drift_table(ref, ref, [column]).iloc[0]
    moved = drift.drift_table(ref, ref + np.nanstd(values), [column]).iloc[0]
    if same["psi"] != 0 or same["ks_d"] != 0 or moved["psi_label"] != "large" or moved["ks_label"] != "notable":
        raise ValueError(f"the drift check does not see a planted shift in {column}")


def table(read, columns) -> pd.DataFrame:
    """read(column) gives {day: values}. One column at a time, so memory stays small."""
    out = []
    for i, c in enumerate(columns):
        by_day = read(c)
        if i == 0:
            self_check(np.concatenate([by_day[d] for d in WEEKEND + WEEKDAYS]), c)
        for view, (old, new) in VIEWS.items():
            a, b = (pd.DataFrame({c: np.concatenate([by_day[d] for d in days])}) for days in (old, new))
            out.append(drift.drift_table(a, b, [c]).assign(view=view))
    return pd.concat(out, ignore_index=True)


def alerts() -> int:
    """Partner tree, seed 0, on the set-up days. The learning days are left out: their scores are in-sample."""
    import json

    from hi_medium_freeze import saved_scores

    frozen = json.loads((hm.ROOT / "docs" / "hi_medium_frozen.json").read_text(encoding="utf-8"))["recipes"]["partner"]
    t = drift.alert_table({d: saved_scores("partner", frozen["length"], 0, d)["score"].to_numpy() for d in hm.PLAN.days("setup")}, frozen["seeds"]["0"]["f1_cutoff"], 50)
    t.to_csv(hm.RES / "hi_medium_alert_drift.csv", index=False, float_format="%.6g", lineterminator="\n")
    print(t.to_string(index=False))
    return 0


def main() -> int:
    if sys.argv[1:] == ["alerts"]:
        return alerts()
    days = hm.PLAN.days("learn") + hm.PLAN.days("setup")
    t = table(lambda c: {d: hm.read("rows", d, [c])[c].to_numpy("float64") for d in days}, hm.COLUMNS["partner"])
    t.to_csv(OUT, index=False, float_format="%.6g", lineterminator="\n")
    for view, v in t.groupby("view", sort=False):
        print(view, v["psi_label"].value_counts().to_dict(), "KS notable:", int((v["ks_label"] == "notable").sum()))
        print(v.nlargest(5, "psi")[["column", "psi", "ks_d"]].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
