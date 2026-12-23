"""Only if the GNN's shuffled-label check fails: how do GNNs that never learned anything score on Sep 11?

The same question as for the trees (scripts/diagnose_hi_medium_shuffle.py). An untrained network has seen no label of any
kind, so whatever it scores above guessing comes from the inputs, not from a leak. Chooses nothing, moves no line.
docs/results/hi_medium_gnn_shuffle_diagnosis.csv. Needs the GPU; quit Ollama first.

  python scripts/diagnose_hi_medium_gnn_shuffle.py
"""

import sys

import hi_medium_gnn as hg
import pandas as pd

import hi_medium_trees as hm
from mulewatch import gnn_dev, metrics

RUNS, FIRST_SEED = 30, 1000  # seeds no trained or shuffled run uses


def untrained_scores(check, runs: int, device="cuda"):
    """One score table per untrained network."""
    for seed in range(FIRST_SEED, FIRST_SEED + runs):
        cfg = hg.config(seed)
        yield seed, gnn_dev.score(gnn_dev.build_model(cfg).to(device).eval(), check, cfg, device=device)


def summary(t: pd.DataFrame, shuffled: pd.DataFrame) -> dict:
    base = float(t["base_rate"].iloc[0])
    return {"untrained_mean_times_guessing": round(t["pr_auc"].mean() / base, 2), "untrained_highest": round(t["pr_auc"].max(), 5),
            "share_of_untrained_above_the_line": round(float((t["pr_auc"] > 2 * base).mean()), 2),
            "shuffled_mean_times_guessing": round(shuffled["pr_auc"].mean() / base, 2), "shuffled_highest": round(shuffled["pr_auc"].max(), 5)}


def main() -> int:
    hg.gpu()
    day = hg.SETUP[-1]
    y, check = hm.day_truth(day)["label"].to_numpy(), gnn_dev.DiskGraphs(hg.GRAPHS, [day])[0]
    out = []
    for seed, s in untrained_scores(check, RUNS):
        out.append({"seed": seed, "kind": "untrained network, no labels", "day": day, "pr_auc": metrics.pr_auc(y, s["score"].to_numpy()), "base_rate": y.mean()})
        print(seed, round(out[-1]["pr_auc"], 5), flush=True)
    t = pd.DataFrame(out)
    t.to_csv(hm.RES / "hi_medium_gnn_shuffle_diagnosis.csv", index=False, float_format="%.6g", lineterminator="\n")
    print(summary(t, pd.read_csv(hm.RES / "hi_medium_shuffled_gnn.csv")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
