"""The trees without their look-back inputs, on the four development days, 3 seeds (docs/release2_dev.md). CPU only.

Repaired tree: the 14 columns built from earlier days are dropped. Partner tree: those, and the 12 partner summaries
of them. The partner "link" columns stay, as the GNN keeps its 3-day graph. docs/results/release2_lookback_trees.csv
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

import diagnose_gnn_shift as shift  # noqa: E402
import release2_dev as dev  # noqa: E402
from mulewatch import features, folds, partners, trees  # noqa: E402

OUT = dev.ROOT / "docs" / "results" / "release2_lookback_trees.csv"
T2 = dev.CFG["tree"]["common"] | dev.CFG["tree"]["settings"]["T2"]
P1 = dev.CFG["partner"]["settings"]["P1"]["leave_out"]
DERIVED = {f"{s}_{how}_{c}" for s in partners.SIDES for how in ("mean", "max") for c in shift.LOOKBACK}
OWN = [c for c in features.FEATURES if c not in shift.LOOKBACK]
COLUMNS = {"tree": OWN, "partner": OWN + [c for g, cs in partners.GROUPS.items() if g != P1 for c in cs if c not in DERIVED]}


def main() -> None:
    dev.require_logged()
    rows = []
    for day in folds.CHECK_DAYS:
        f = dev.load(day)
        for recipe, columns in COLUMNS.items():
            for seed in dev.CFG["choose"]["seeds"]:
                b = trees.fit(f.learn_rows(), columns, T2, seed, before=f.day)
                m = folds.measure(f.check_truth(), trees.score(b, f.check_rows(), columns), draws=0)
                rows.append({"recipe": recipe, "seed": seed, "day": day, "columns": len(columns), "pr_auc": m["pr_auc"],
                             "recall_50_per_10k": m["recall_50_per_10k"], **dev.STATE})
                print(recipe, seed, day, round(m["pr_auc"], 4), flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False, float_format="%.6g", lineterminator="\n")


if __name__ == "__main__":
    main()
