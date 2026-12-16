"""Score the Day 5 simple rules on VALIDATION (Sep 7-8) and save docs/results/results.csv.

Run:  .venv/Scripts/python scripts/run_baselines.py     (after scripts/build_splits.py)
Prints the table and checks it against the numbers measured in Day 5 Stage A. There is
deliberately no option here to score the test or stress parts.
"""

import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mulewatch import baselines, db, metrics, splits  # noqa: E402

RESULTS = ROOT / "docs" / "results" / "results.csv"
FILES = dict(out_dir=ROOT / "data" / "splits", manifest_path=ROOT / "docs" / "split_manifest.json")
EXPECTED = {  # measured separately in Stage A: PR-AUC, PR-AUC without hubs, hits in 100 on Sep 7 and 8
    "random": (0.00362, 0.00356, 0.34, 0.38),
    "transfers today": (0.02432, 0.00617, 17, 16),
    "counterparties today": (0.02700, 0.00827, 19, 16.6),
    "ACH share": (0.02333, 0.02366, 2.98, 3.5),
    "ACH count": (0.02513, 0.02549, 5, 4),
    "hubs first": (0.01848, 0.00356, 15.28, 12.32),
}
NOTE_F1 = "F1 cut-off chosen on these same validation days, so F1 is slightly flattering"
NOTE_HUBS = "diagnostic, not a rule to beat: uses the whole-period hub tag"


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def save_results(new: pd.DataFrame, path: Path) -> None:
    """Add the rows to the CSV. Rows of the same run and part are replaced, others are kept."""
    path = Path(path)
    if path.exists():
        old = pd.read_csv(path)
        again = pd.MultiIndex.from_frame(old[["run", "part"]]).isin(
            pd.MultiIndex.from_frame(new[["run", "part"]]))
        new = pd.concat([old[~again], new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False, float_format="%.6g", lineterminator="\n")


def main() -> int:
    con = db.connect(ROOT / "data" / "mulewatch.duckdb", read_only=True)
    checksum = splits.verify(**FILES)["account_days"][:16]
    commit, dirty = git("rev-parse", "--short", "HEAD"), bool(git("status", "--porcelain", "--", "src", "scripts"))
    truth = baselines.truth(con, "validation", **FILES)
    risk = baselines.format_risk(con, **FILES)
    print("Laundering rate per payment format, TRAIN rows only:")
    print(risk.to_string(index=False, formatters={"rate": "{:.4%}".format}), "\n")

    runs = {name: ("floor", s) for name, s in baselines.rule_scores(con, "validation", **FILES).items()}
    runs["hubs first"] = ("diagnostic", baselines.hubs_first_diagnostic(con, "validation", **FILES))
    tables = []
    for name, (kind, scores) in runs.items():
        t = metrics.evaluate(truth, scores)
        head = pd.DataFrame({"run": name, "kind": kind, "part": "validation",
                             "split_checksum": checksum, "git_commit": commit, "uncommitted_code": dirty},
                            index=t.index)
        t = pd.concat([head, t], axis=1)
        t["notes"] = NOTE_F1 + ("; " + NOTE_HUBS if kind == "diagnostic" else "")
        tables.append(t)
    results = pd.concat(tables, ignore_index=True)
    save_results(results, RESULTS)

    by = results.set_index(["run", "view"])
    day1, day2 = "2022-09-07", "2022-09-08"
    print(f"VALIDATION, {len(truth):,} account-days, {int(truth['label'].sum()):,} positive. "
          f"Most that 100 alerts a day can find: {by.loc[('random', day1), 'ceiling_100']:.1%} "
          f"and {by.loc[('random', day2), 'ceiling_100']:.1%} of each day's positives.")
    print(f"{'rule':22}{'PR-AUC':>8} {'(95% range)':>17}{'no hubs':>9}{'F1':>7}{'  hits/100 Sep 7, 8':>20}{'recall':>8}")
    ok = True
    for name, want in EXPECTED.items():
        a = by.loc[(name, "all")]
        got = (a["pr_auc"], by.loc[(name, "no hubs"), "pr_auc"],
               by.loc[(name, day1), "hits_100"], by.loc[(name, day2), "hits_100"])
        good = (abs(got[0] - want[0]) < 6e-6 and abs(got[1] - want[1]) < 6e-6
                and abs(got[2] - want[2]) < 0.051 and abs(got[3] - want[3]) < 0.051)
        ok &= good
        print(f"{name:22}{got[0]:8.4f} {a['pr_auc_low']:8.4f}-{a['pr_auc_high']:.4f}  {got[1]:8.4f}{a['f1']:7.3f}"
              f"{got[2]:11.2f}, {got[3]:5.2f}  {a['recall_100']:8.2%}", "" if good else f"  DIFFERS from Stage A {want}")
    print("\nAll numbers match Stage A." if ok else "\nSOME NUMBERS DIFFER FROM STAGE A: stop and explain.")
    print(f"Saved {len(results)} rows to {RESULTS.relative_to(ROOT).as_posix()}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
