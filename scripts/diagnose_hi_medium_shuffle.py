"""Why do models taught random labels score about twice guessing on Sep 11? Uses the set-up day only; chooses nothing.

Idea: positives are not spread evenly over the columns (one column alone already reaches 0.047), so ANY score built
from them ranks above guessing on average, taught or not. Test: scores that never saw a label of any kind.
Each is a random weighting of the column ranks. docs/results/hi_medium_shuffle_diagnosis.csv

  python scripts/diagnose_hi_medium_shuffle.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import hi_medium_trees as hm  # noqa: E402
from mulewatch import metrics  # noqa: E402

RUNS = 200


def main() -> None:
    day, columns = hm.PLAN.days("setup")[-1], hm.COLUMNS["partner"]
    y = hm.read("truth", day, ["node_id", "label"])["label"].to_numpy().astype(int)
    ranks = hm.read("rows", day, columns).rank(pct=True).fillna(0.0).to_numpy("float32") - 0.5
    out = [{"run": i, "kind": "random weights, no labels", "pr_auc": metrics.pr_auc(y, ranks @ np.random.default_rng(i).standard_normal(len(columns)).astype("float32"))}
           for i in range(RUNS)]
    out += [{"run": i, "kind": "random numbers, no columns", "pr_auc": metrics.pr_auc(y, np.random.default_rng(i).random(len(y)))} for i in range(20)]
    t = pd.DataFrame(out).assign(base_rate=y.mean())
    t.to_csv(hm.RES / "hi_medium_shuffle_diagnosis.csv", index=False, float_format="%.6g", lineterminator="\n")
    print(t.groupby("kind")["pr_auc"].describe().round(5).to_string())
    print(f"guessing {y.mean():.5f}; share above 2x guessing:", t.assign(a=t.pr_auc > 2 * y.mean()).groupby("kind")["a"].mean().to_dict())
    busy = hm.read("rows", day, ["out_count", "in_count"]).sum(axis=1)
    fifth = pd.qcut(busy.rank(method="first"), 5, labels=False)
    print("share of positives by fifth of activity (quietest first):", pd.Series(y).groupby(fifth).mean().round(5).tolist())


if __name__ == "__main__":
    main()
