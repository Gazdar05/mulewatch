"""Release 2 step 6: the GNN on the four development checks (docs/release2_dev.md). Quit Ollama first.

  python scripts/release2_gnn.py settings   6 settings, seed 0, four days
  python scripts/release2_gnn.py seeds      the chosen setting with the other seeds
  python scripts/release2_gnn.py shuffled   20 runs with labels in random order, Sep 6
Two workers share the GPU, each with half of the 6,500 MiB limit. Runs already in the log are skipped, so a
stopped run can be started again. The GPU check runs once, before the workers start.
"""

import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

import release2_dev as dev  # noqa: E402
from mulewatch import db, folds, gnn, gnn_dev, gpu_guard  # noqa: E402

LIMIT_MIB = 6500
WORKERS = 2
SHARES = (("2022-09-05", "2022-09-08"), ("2022-09-06", "2022-09-07"))  # 2 + 5 and 3 + 4 learning days: equal work
SETTINGS = {n: dev.CFG["gnn"]["common"] | s for n, s in dev.CFG["gnn"]["settings"].items()}
SHUFFLE_DAY = "2022-09-06"


def jobs(what: str, worker: int) -> list[tuple]:
    """(recipe, setting, seed, day) for one worker, day by day so each day's graphs are built once."""
    if what == "settings":
        return [("gnn", n, 0, d) for d in SHARES[worker] for n in SETTINGS]
    best = dev.choose("gnn", list(SETTINGS))
    if what == "seeds":
        return [("gnn", best, s, d) for d in SHARES[worker] for s in dev.CFG["choose"]["seeds"][1:]]
    return [("shuffled", best, s, SHUFFLE_DAY) for s in range(dev.CFG["shuffled"]["runs"]) if s % WORKERS == worker]


def work(what: str, worker: int) -> None:
    import torch

    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    total = torch.cuda.get_device_properties(0).total_memory / 2**20
    torch.cuda.set_per_process_memory_fraction(LIMIT_MIB / WORKERS / total)  # above it: an error, not a spill
    n_nodes = int(db.connect(dev.ROOT / "data" / "mulewatch.duckdb", read_only=True).execute("SELECT count(*) FROM accounts").fetchone()[0])
    base = gnn.load_config(dev.ROOT / "configs" / "gnn.toml")
    f = fit = check = None
    for recipe, name, seed, day in jobs(what, worker):
        if dev.logged(recipe, name, seed, day):
            continue
        if f is None or str(f.day.date()) != day:
            f = fit = check = None
            f = dev.load(day, edges=True)
            fit, check = gnn_dev.graphs(f, n_nodes)
        s = SETTINGS[name]
        cfg = gnn_dev.config(base, s, seed)
        r = gnn_dev.fit(fit, cfg, s["epochs"], s["weight"], before=f.day, shuffle_seed=seed if recipe == "shuffled" else None)
        if r.peak_mib > LIMIT_MIB:
            sys.exit(f"STOP: {name} peaked at {r.peak_mib:.0f} MiB")
        detail = dev.json.dumps(s | {"last_loss": round(r.history[-1]["loss"], 5)})
        dev.record(recipe, name, seed, f, gnn_dev.score(r.model, check, cfg), r.seconds, detail=detail, peak_mib=round(r.peak_mib))


def main(what: str) -> int:
    dev.require_logged()
    print(f"GPU free: {gpu_guard.check_now()} MiB", flush=True)
    procs = [subprocess.Popen([sys.executable, __file__, what, str(i)]) for i in range(WORKERS)]
    codes = [p.wait() for p in procs]
    if any(codes):
        print("a worker stopped:", codes)
        return 1
    if what == "settings":
        dev.choose("gnn", list(SETTINGS))
    if what == "shuffled":
        r = pd.read_csv(dev.RUNS)
        best = dev.choose("gnn", list(SETTINGS))
        real = r.query("recipe == 'gnn' and setting == @best and day == @SHUFFLE_DAY")
        print(gnn_dev.shuffled_verdict(real["pr_auc"].min(), r.query("recipe == 'shuffled'")["pr_auc"],
                                       real["base_rate"].iloc[0], dev.CFG["shuffled"]["max_mean_times_base"]))
    return 0


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or sys.argv[1] not in ("settings", "seeds", "shuffled"):
        sys.exit(__doc__)
    sys.exit(work(sys.argv[1], int(sys.argv[2])) if len(sys.argv) == 3 else main(sys.argv[1]))
