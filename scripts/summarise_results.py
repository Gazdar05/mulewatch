"""Day 10 (wording updated Day 15): write docs/results/summary.md, a readable table generated from docs/results/results.csv.

Run:  .venv/Scripts/python scripts/summarise_results.py
results.csv stays the official record; this file is only a view of it. Validation only.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS, SUMMARY = ROOT / "docs" / "results" / "results.csv", ROOT / "docs" / "results" / "summary.md"
KIND_ORDER = {"floor": 0, "diagnostic": 1, "model": 2, "ablation": 3}


def _num(v) -> str:
    return "-" if pd.isna(v) else f"{v:.4f}"


def headline(results: pd.DataFrame) -> pd.DataFrame:
    """One row per run: PR-AUC with its range, without hubs, new accounts, F1, the 100-a-day list."""
    r = results[results["part"] == "validation"]
    runs = r[["run", "kind"]].drop_duplicates()
    runs = runs.assign(o=runs["kind"].map(KIND_ORDER)).sort_values("o", kind="stable")
    rows = []
    for run, kind in zip(runs["run"], runs["kind"]):
        v = r[r["run"] == run].set_index("view")
        a = v.loc["all"]
        new = v.loc["new accounts", "pr_auc"] if "new accounts" in v.index else float("nan")
        rows.append({"run": run, "kind": kind, "PR-AUC": f"{a['pr_auc']:.4f} ({a['pr_auc_low']:.4f}-{a['pr_auc_high']:.4f})",
                     "no hubs": _num(v.loc["no hubs", "pr_auc"]), "new accounts": _num(new), "F1": f"{a['f1']:.3f}",
                     "precision at 100": f"{a['precision_100']:.3f}",
                     "recall at 100 / ceiling": f"{100 * a['recall_100']:.1f}% / {100 * a['ceiling_100']:.1f}%"})
    return pd.DataFrame(rows)


def render(table: pd.DataFrame) -> str:
    head = "| " + " | ".join(table.columns) + " |\n|" + "---|" * len(table.columns) + "\n"
    body = "".join("| " + " | ".join(str(x) for x in row) + " |\n" for row in table.itertuples(index=False))
    return ("# Results summary (validation, Sep 7-8)\n\n"
            "Generated from docs/results/results.csv by scripts/summarise_results.py; do not edit by hand. "
            "Evaluated on a public synthetic benchmark (IBM AMLworld HI-Small), validation days only; the test days "
            "are locked until Day 18. PR-AUC is pooled over both days with its 95% range (200 bootstrap draws over "
            "accounts); \"new accounts\" leaves out every account positive on Sep 3-6. F1 uses a cut-off chosen on "
            "these same days, so it is slightly flattering. Floor rules and the hubs-first diagnostic are from Day 5; "
            "the tree and its ablations from Days 9-10; the GNN from Day 15 (docs/gnn_definition.md).\n\n" + head + body)


def main() -> int:
    text = render(headline(pd.read_csv(RESULTS)))
    SUMMARY.write_text(text, encoding="utf-8", newline="\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
