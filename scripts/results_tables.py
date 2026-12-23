"""Release 2 tables as Markdown, made from the saved result files, so no number in a document is typed by hand.

  python scripts/results_tables.py setup    HI-Medium Sep 9-11 (chose lengths and cut-offs, not a result)
  python scripts/results_tables.py test     HI-Medium Sep 12-16, once those days were opened
tests/test_release2_docs.py checks that the model card holds exactly these tables.
"""

import sys
from pathlib import Path

import pandas as pd

RES = Path(__file__).resolve().parents[1] / "docs" / "results"
NAMES = {"tree": "Repaired tree", "partner": "Partner tree", "gnn": "GNN"}
FILES = {"setup": "hi_medium_setup_{}.csv", "test": "hi_medium_test_{}.csv"}
RUNS = {"setup": "report", "test": "runs"}


def table(head: list[str], rows: list[list[str]]) -> str:
    return "\n".join("| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head), *rows])


def day_name(day: str) -> str:
    return "average" if day == "all days" else f"Sep {int(day[-2:])}"


def tables(which: str, folder: Path = RES) -> list[str]:
    """Scores with ranges, differences, alert budgets, and each seed on its own."""
    read = lambda part: pd.read_csv(folder / FILES[which].format(part))
    ranges, differences, runs = read("ranges"), read("differences"), read(RUNS[which])
    days = list(ranges["day"].unique())
    r = ranges.set_index(["recipe", "day"])
    out = [table(["PR-AUC (3 seeds averaged)", *map(day_name, days)],
                 [[NAMES[m], *(f"{r.loc[(m, d), 'pr_auc']:.3f} ({r.loc[(m, d), 'low']:.3f} to {r.loc[(m, d), 'high']:.3f})" for d in days)] for m in NAMES])]
    rows = []
    for pair, g in differences.groupby("pair", sort=False):
        a, b = pair.split(" minus ")
        g = g.set_index("day")
        rows.append([f"{NAMES[a]} minus {NAMES[b]}", *(f"{g.loc[d, 'difference']:+.3f} ({g.loc[d, 'low']:+.3f} to {g.loc[d, 'high']:+.3f})" for d in days)])
    out.append(table(["Difference", *map(day_name, days)], rows))
    mean = runs.groupby("recipe").mean(numeric_only=True)
    budgets = [("100", "100"), ("5_per_10k", "5 per 10,000"), ("50_per_10k", "50 per 10,000")]
    out.append(table(["Average over days and seeds", *(f"precision / recall at {n}" for _, n in budgets), "F1"],
                     [[NAMES[m], *(f"{mean.loc[m, f'precision_{k}']:.3f} / {mean.loc[m, f'recall_{k}']:.3f}" for k, _ in budgets), f"{mean.loc[m, 'f1']:.3f}"] for m in NAMES]))
    one = runs.set_index(["recipe", "seed", "day"])["pr_auc"]
    out.append(table(["PR-AUC of seeds 0 / 1 / 2", *(day_name(d) for d in days if d != "all days")],
                     [[NAMES[m], *(" / ".join(f"{one[m, s, d]:.3f}" for s in (0, 1, 2)) for d in days if d != "all days")] for m in NAMES]))
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in FILES:
        sys.exit(__doc__)
    if not (RES / FILES[sys.argv[1]].format("ranges")).exists():
        sys.exit("pending: these days have no saved result")
    print("\n\n".join(tables(sys.argv[1])))
