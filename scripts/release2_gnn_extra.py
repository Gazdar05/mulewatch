"""Release 2 step 6, two extra checks written AFTER the six settings were seen. They choose nothing.

1. G6 with seeds 1 and 2. The committed rule chose G4, but only because of Sep 5; without that day G6 is best.
   Both are shown, so the GNN is not undersold.
2. Why is the GNN so weak on Sep 5? It learned from two weekend days only. Four fits of setting G2, seed 0:
     more_epochs   learn Sep 3-4, 40 epochs, check Sep 5   -> good if it was simply trained too little
     weekend       learn Sep 3-4, 13 epochs, check Sep 6   -> weak again if weekend days teach too little
     with_monday   learn Sep 4-5, 13 epochs, check Sep 6   -> two days as well, but one is a weekday
     tree_weekend  the partner tree, learn Sep 3-4, check Sep 6 (for comparison)
   docs/results/release2_sep5_diagnosis.csv

  python scripts/release2_gnn_extra.py      (GPU: quit Ollama first)
"""

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

import release2_gnn as rg  # noqa: E402
from mulewatch import db, features, folds, gnn, gnn_dev, gpu_guard, partners, trees  # noqa: E402

dev = rg.dev
OUT = dev.ROOT / "docs" / "results" / "release2_sep5_diagnosis.csv"
CASES = {"more_epochs": ("2022-09-05", ("2022-09-03", "2022-09-04"), 40), "weekend": ("2022-09-06", ("2022-09-03", "2022-09-04"), 13),
         "with_monday": ("2022-09-06", ("2022-09-04", "2022-09-05"), 13)}
JOBS = ([("gnn", "G6", s, d) for d in ("2022-09-05", "2022-09-08") for s in (1, 2)] + ["more_epochs"],
        [("gnn", "G6", s, d) for d in ("2022-09-06", "2022-09-07") for s in (1, 2)] + ["weekend", "with_monday", "tree_weekend"])


def only_days(f: folds.Fold, days) -> folds.Fold:
    keep = pd.to_datetime([*days, f.day])
    return folds.Fold(f.day, f.rows[f.rows["day"].isin(keep)], f.truth[f.truth["day"].isin(keep)], f.edges, f.hubs, f.rates)


def diagnose(case: str, n_nodes: int, base: dict) -> None:
    if case == "tree_weekend":
        f, days, epochs = only_days(dev.load("2022-09-06"), CASES["weekend"][1]), CASES["weekend"][1], None
        c = [*features.FEATURES, *(x for g, cs in partners.GROUPS.items() if g != "activity" for x in cs)]
        s = trees.score(trees.fit(f.learn_rows(), c, dev.CFG["tree"]["common"] | dev.CFG["tree"]["settings"]["T2"], 0, before=f.day), f.check_rows(), c)
    else:
        day, days, epochs = CASES[case]
        f = only_days(dev.load(day, edges=True), days)
        fit, check = gnn_dev.graphs(f, n_nodes)
        cfg = gnn_dev.config(base, rg.SETTINGS["G2"], 0)
        s = gnn_dev.score(gnn_dev.fit(fit, cfg, epochs, "sqrt", before=f.day).model, check, cfg)
    m = folds.measure(f.check_truth(), s)
    row = {"case": case, "check_day": str(f.day.date()), "learned_from": " ".join(days), "epochs": epochs,
           "learning_rows": len(f.learn_rows()), "learning_positives": int(f.learn_rows()["label"].sum()),
           **{k: m[k] for k in ("pr_auc", "pr_auc_low", "pr_auc_high")}, **dev.STATE}
    with dev.one_writer():
        old = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame()
        pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(OUT, index=False, float_format="%.6g", lineterminator="\n")
    print(case, round(m["pr_auc"], 4), flush=True)


def work(worker: int) -> None:
    rg.jobs = lambda what, w: [j for j in JOBS[w] if isinstance(j, tuple)]
    rg.work("extra", worker)
    n_nodes = int(db.connect(dev.ROOT / "data" / "mulewatch.duckdb", read_only=True).execute("SELECT count(*) FROM accounts").fetchone()[0])
    done = set(pd.read_csv(OUT)["case"]) if OUT.exists() else set()
    for case in (j for j in JOBS[worker] if isinstance(j, str) and j not in done):
        diagnose(case, n_nodes, gnn.load_config(dev.ROOT / "configs" / "gnn.toml"))


if __name__ == "__main__":
    if len(sys.argv) == 2:
        sys.exit(work(int(sys.argv[1])))
    dev.require_logged()
    print(f"GPU free: {gpu_guard.check_now()} MiB", flush=True)
    procs = [subprocess.Popen([sys.executable, __file__, str(i)]) for i in range(rg.WORKERS)]
    sys.exit(int(any([p.wait() for p in procs])))
