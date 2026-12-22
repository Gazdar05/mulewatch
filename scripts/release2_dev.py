"""Release 2 development on HI-Small, steps 3-5 (docs/release2_dev.md). Reads Sep 1-8 only.

  python scripts/release2_dev.py build --day 2022-09-06   features and transfers of one check, to data/release2/
  python scripts/release2_dev.py reproduce                release 1 numbers with the release 1 settings
  python scripts/release2_dev.py old                      the two release 1 tree recipes on the four checks
  python scripts/release2_dev.py tree                     step 4: 6 settings, then the chosen one with 3 seeds
  python scripts/release2_dev.py singles                  step 5: every column alone (a leak check)
  python scripts/release2_dev.py partner                  step 5: 6 column sets, then the chosen one with 3 seeds
  python scripts/release2_dev.py compare                  every chosen recipe against the others, by day
Every run adds a row to docs/results/release2_dev_runs.csv; scores go to data/release2/ (gitignored).
"""

import argparse
import json
import os
import subprocess
import sys
import time
import tomllib
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from mulewatch import compare, db, features, folds, metrics, model, partners, rings, trees  # noqa: E402

OUT = ROOT / "data" / "release2"
RUNS = ROOT / "docs" / "results" / "release2_dev_runs.csv"
FILES = dict(out_dir=ROOT / "data" / "splits", manifest_path=ROOT / "docs" / "split_manifest.json")
PATTERNS = ROOT / "data" / "raw" / "HI-Small_Patterns.txt"
CFG = tomllib.loads((ROOT / "configs" / "release2.toml").read_text(encoding="utf-8"))
LOG_ROW = "Release 2 development"


def git(*a) -> str:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


# The code and settings are read when the program starts, so their git state is noted then, not after each run.
STATE = {"git_commit": git("rev-parse", "--short", "HEAD"),
         "uncommitted_code": bool(git("status", "--porcelain", "--", "src", "scripts", "configs"))}


def require_logged() -> None:
    log = (ROOT / "docs" / "validation_use_log.md").read_text(encoding="utf-8")
    if LOG_ROW not in log or git("status", "--porcelain", "--", "configs/release2.toml", "docs/validation_use_log.md"):
        sys.exit("REFUSED: log the development use of Sep 7-8 and commit configs/release2.toml first")


def build(day: str) -> None:
    require_logged()
    t = time.time()
    con = db.connect(ROOT / "data" / "mulewatch.duckdb", read_only=True)
    con.execute("SET memory_limit = '4GB'")
    f = folds.build(con, day, PATTERNS, FILES)
    OUT.mkdir(parents=True, exist_ok=True)
    _write(f.rows, OUT / f"rows_{day}.parquet")
    _write(f.truth, OUT / f"truth_{day}.parquet")
    _write(f.edges, OUT / f"edges_{day}.parquet")
    (OUT / f"meta_{day}.json").write_text(json.dumps({"hubs": sorted(f.hubs), "rates": f.rates}), encoding="utf-8")
    c = f.check_truth()
    print(f"{day}: {len(f.learn_rows()):,} learning rows, {len(c):,} check rows, {int(c.label.sum())} positives in "
          f"{c.loc[c.label == 1, 'ring'].nunique()} rings, {len(f.hubs)} hubs, {time.time() - t:.0f}s")


def _write(frame: pd.DataFrame, path: Path) -> None:
    con = db.connect(":memory:")
    con.register("out_frame", frame)
    con.execute(f"COPY (SELECT * FROM out_frame) TO '{path.as_posix()}' (FORMAT parquet)")


def _read(path: Path) -> pd.DataFrame:
    return db.connect(":memory:").execute(f"SELECT * FROM read_parquet('{path.as_posix()}')").df()


def load(day: str, edges: bool = False) -> folds.Fold:
    folds.check_day(day)
    meta = json.loads((OUT / f"meta_{day}.json").read_text(encoding="utf-8"))
    e = _read(OUT / f"edges_{day}.parquet") if edges else pd.DataFrame()
    return folds.Fold(pd.Timestamp(day), _read(OUT / f"rows_{day}.parquet"), _read(OUT / f"truth_{day}.parquet"), e,
                      set(meta["hubs"]), meta["rates"])


@contextmanager
def one_writer():
    """Two GNN workers share the run log: one writes at a time."""
    lock = OUT / "log.lock"
    for _ in range(600):
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
            break
        except (FileExistsError, PermissionError):
            time.sleep(0.1)
    else:
        raise TimeoutError(f"{lock} is still there after a minute: delete it if no run is going")
    try:
        yield
    finally:
        lock.unlink()


def logged(recipe: str, setting: str, seed: int, day: str) -> bool:
    if not RUNS.exists():
        return False
    r = pd.read_csv(RUNS)
    return bool(((r.recipe == recipe) & (r.setting == setting) & (r.seed == seed) & (r.day == day)).any())


def record(recipe: str, setting: str, seed: int, f: folds.Fold, scores: pd.DataFrame, seconds: float, **more) -> dict:
    day = str(f.day.date())
    (OUT / "scores").mkdir(parents=True, exist_ok=True)
    _write(scores, OUT / "scores" / f"{recipe}-{setting}-s{seed}-{day}.parquet")
    m = folds.measure(f.check_truth(), scores)
    if m["pr_auc"] > CFG["stop"]["leak_pr_auc"]:
        sys.exit(f"STOP: {recipe} {setting} scores {m['pr_auc']:.4f} on {day}: check for leakage")
    row = {"recipe": recipe, "setting": setting, "seed": seed, "day": day} | m | {"seconds": round(seconds, 1), "columns": more.get("columns"),
           "detail": more.get("detail", ""), "peak_mib": more.get("peak_mib"), **STATE}
    with one_writer():
        if logged(recipe, setting, seed, day):
            raise ValueError(f"{recipe} {setting} seed {seed} {day} is already in the log")
        old = pd.read_csv(RUNS) if RUNS.exists() else pd.DataFrame()
        pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(RUNS, index=False, float_format="%.6g", lineterminator="\n")
    print(f"{recipe:8s} {setting:3s} seed {seed} {day}  PR-AUC {m['pr_auc']:.4f} ({m['pr_auc_low']:.4f}-{m['pr_auc_high']:.4f})  "
          f"P@100 {m['precision_100']:.2f}  largest {m['largest_score']:.1f}  {seconds:.0f}s", flush=True)
    return row


def choose(recipe: str, names) -> str:
    """The rule in configs/release2.toml: best mean over the four days; within `noise`, the first listed."""
    t = pd.read_csv(RUNS).query("recipe == @recipe and seed == 0")
    mean = t.groupby("setting")["pr_auc"].agg(["mean", "count"])
    if set(mean.index) != set(names) or (mean["count"] != len(folds.CHECK_DAYS)).any():
        raise ValueError("every setting needs one seed-0 run on every check day")
    ok = [n for n in names if mean.loc[n, "mean"] >= mean["mean"].max() - CFG["choose"]["noise"]]
    print(mean.round(4).to_string(), f"\nchosen for {recipe}: {ok[0]}")
    return ok[0]


def run_tree(recipe: str, name: str, setting: dict, columns, seeds, fs: dict) -> None:
    for seed in seeds:
        for day, f in fs.items():
            t = time.time()
            b = trees.fit(f.learn_rows(), columns, setting, seed, before=f.day)
            record(recipe, name, seed, f, trees.score(b, f.check_rows(), columns), time.time() - t, columns=len(columns), detail=json.dumps(setting))


def steps_4_5(which: str) -> None:
    require_logged()
    common = CFG["tree"]["common"]
    settings = {n: common | s for n, s in CFG["tree"]["settings"].items()}
    fs = {d: load(d) for d in folds.CHECK_DAYS}
    if which == "tree":
        for n, s in settings.items():
            run_tree("tree", n, s, features.FEATURES, [0], fs)
        best = choose("tree", list(settings))
        run_tree("tree", best, settings[best], features.FEATURES, CFG["choose"]["seeds"][1:], fs)
        return
    s = settings[choose("tree", list(settings))]
    cols = {n: [*features.FEATURES, *(c for g, cs in partners.GROUPS.items() if g != p["leave_out"] for c in cs)]
            for n, p in CFG["partner"]["settings"].items()}
    for n, c in cols.items():
        run_tree("partner", n, s, c, [0], fs)
    best = choose("partner", list(cols))
    run_tree("partner", best, s, cols[best], CFG["choose"]["seeds"][1:], fs)


def singles() -> None:
    """Step 5 leak check: every column alone, read both ways up, on each check day. An empty value ranks last."""
    require_logged()
    out = []
    for day in folds.CHECK_DAYS:
        f = load(day)
        r = f.check_rows().merge(f.check_truth()[["node_id", "label"]], on="node_id", validate="one_to_one")
        y = r["label"].to_numpy()
        for c in trees.ALLOWED:
            v = r[c].to_numpy("float64")
            up, down = (metrics.pr_auc(y, np.where(np.isnan(v), -np.inf, s * v)) for s in (1, -1))
            out.append({"day": day, "column": c, "new": c in partners.COLUMNS, "pr_auc_high_first": up,
                        "pr_auc_low_first": down, "best": max(up, down), "base_rate": y.mean()})
    t = pd.DataFrame(out)
    t.to_csv(ROOT / "docs" / "results" / "release2_single_columns.csv", index=False, float_format="%.6g", lineterminator="\n")
    top = t.pivot(index=["new", "column"], columns="day", values="best")
    print(top.loc[top.max(axis=1).sort_values(ascending=False).index].head(14).round(4).to_string())
    over = sorted(t.loc[t["new"] & (t["best"] > 0.10), "column"].unique())
    print("partner columns above 0.10 alone:", over or "none")


def scores_of(recipe: str, setting: str, seeds) -> list:
    return [pd.concat([_read(OUT / "scores" / f"{recipe}-{setting}-s{s}-{d}.parquet") for d in folds.CHECK_DAYS]) for s in seeds]


def compare_recipes() -> None:
    """The chosen setting of every finished recipe against the others, by day, with ring-based ranges."""
    con = db.connect(ROOT / "data" / "mulewatch.duckdb", read_only=True)
    last = pd.Timestamp(folds.CHECK_DAYS[-1])
    links = rings.laundering_links(con, PATTERNS, until=last + pd.Timedelta(days=1))
    links = links[links["day"].isin(pd.to_datetime(list(folds.CHECK_DAYS)))]
    truth = pd.concat([load(d).check_truth() for d in folds.CHECK_DAYS], ignore_index=True)
    truth["ring"] = rings.ring_ids(truth["node_id"], links, load(folds.CHECK_DAYS[-1]).hubs).to_numpy()
    sizes = truth[truth["label"] == 1].groupby("ring").size()
    print(f"{int(truth['label'].sum())} positives in {len(sizes)} rings over the four days, the largest holds {sizes.max()}")
    seeds, runs = CFG["choose"]["seeds"], pd.read_csv(RUNS)
    chosen = {"old": ("old", "v2", [0])}
    for recipe in ("tree", "partner", "gnn"):
        if (runs.query("recipe == @recipe").groupby("setting").size().max()) == len(seeds) * len(folds.CHECK_DAYS):
            chosen[recipe] = (recipe, choose(recipe, list(CFG[recipe]["settings"])), seeds)
    if "gnn" in chosen and len(runs.query("recipe == 'gnn' and setting == 'G6'")) == len(seeds) * len(folds.CHECK_DAYS):
        chosen["gnn_G6"] = ("gnn", "G6", seeds)  # shown beside the chosen setting, never instead of it (release2_gnn_extra.py)
    s = {n: scores_of(*c) for n, c in chosen.items()}
    out = [compare.daily_difference(truth, s[a], s[b]).assign(a=a, b=b)
           for a, b in (("tree", "old"), ("partner", "tree"), ("gnn", "tree"), ("gnn", "partner"), ("gnn_G6", "partner")) if a in s and b in s]
    out = pd.concat(out)[["a", "b", "day", "difference", "low", "high"]]
    out["reading"] = [compare.verdict(r.low, r.high, r.a, r.b) for r in out.itertuples()]
    out.to_csv(ROOT / "docs" / "results" / "release2_dev_compare.csv", index=False, float_format="%.6g", lineterminator="\n")
    print(out.round(4).to_string(index=False))


def old() -> None:
    """Release 1's two frozen tree recipes, refitted for each check: 40 columns, full weight, the old starting score."""
    require_logged()
    v2 = json.loads((ROOT / "docs" / "tree_v2_manifest.json").read_text(encoding="utf-8"))
    import lightgbm as lgb
    recipes = {"v1": (922, {}), "v2": (448, {"lambda_l2": 0.0, "min_sum_hessian_in_leaf": 0.001, "max_delta_step": 1.0, "learning_rate": 0.1})}
    assert "448" in json.dumps(v2), "tree v2's frozen rounds"
    cols = list(features.FEATURES)
    for day in folds.CHECK_DAYS:
        f = load(day)
        r = f.learn_rows()
        for name, (rounds, extra) in recipes.items():
            t = time.time()
            params = model.BASE_PARAMS | {"num_leaves": 15, "min_child_samples": 200, "scale_pos_weight": trees.positive_weight(r["label"], "full")} | extra
            b = lgb.train(params, lgb.Dataset(r[cols].to_numpy("float64"), label=r["label"].to_numpy()), num_boost_round=rounds)
            record("old", name, 0, f, trees.score(b, f.check_rows(), cols), time.time() - t, columns=40, detail=json.dumps({"rounds": rounds} | extra))


def reproduce() -> None:
    """The release 1 code and settings still give the release 1 numbers. TRAIN days only."""
    import train_tree as tt

    con = db.connect(ROOT / "data" / "mulewatch.duckdb", read_only=True)
    fit_rows, check = model.holdout_parts(tt.train_rows(con))
    want = pd.read_csv(ROOT / "docs" / "results" / "holdout.csv").set_index(["num_leaves", "min_leaf"]).loc[(15, 200)]
    b = model.fit(fit_rows, features.FEATURES, 15, 200, 5000, stop_rows=check)
    got = metrics.pr_auc(check["label"], model.score(b, check, features.FEATURES)["score"])
    print(f"tree v1 on Sep 6: {got:.6f} after {b.best_iteration} rounds; release 1 logged {want.pr_auc_all:.6f} after {int(want.best_round)}")
    f = load("2022-09-06")
    saved = features.load_features("train", features_dir=ROOT / "data" / "features", manifest_path=ROOT / "docs" / "feature_manifest.json")
    saved["day"] = pd.to_datetime(saved["day"])
    saved = saved[saved["day"] >= model.LEARN_START]
    m = saved.merge(f.rows, on=["node_id", "day"], suffixes=("", "_new"), validate="one_to_one")
    diff = {c: float((m[c] - m[c + "_new"]).abs().max()) for c in features.FEATURES}
    moved = {c: round(v, 4) for c, v in diff.items() if v > 1e-9}
    hubs = set(con.execute("SELECT node_id FROM accounts WHERE is_hub").df()["node_id"].astype(int))
    print("columns that differ from release 1 (rates learned without Sep 6):", moved)
    same_hubs = all(set(load(d).hubs) == hubs for d in folds.CHECK_DAYS)
    only_rates = all("usd" in c or "match" in c for c in moved)  # only money columns use the currency rates
    empty_same = all((m[c].isna() == m[c + "_new"].isna()).all() for c in features.FEATURES)
    ok = abs(got - want.pr_auc_all) < 1e-5 and b.best_iteration == int(want.best_round) and len(m) == len(saved) and empty_same and same_hubs and only_rates
    print(f"15 hubs on every check: {same_hubs and len(hubs) == 15}; only money columns moved: {only_rates}; same empty cells: {empty_same}")
    print("REPRODUCED" if ok else "NOT REPRODUCED")
    sys.exit(0 if ok else 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["build", "reproduce", "old", "tree", "singles", "partner", "compare"])
    ap.add_argument("--day")
    a = ap.parse_args()
    {"build": lambda: build(a.day), "reproduce": reproduce, "old": old, "singles": singles, "compare": compare_recipes}.get(a.what, lambda: steps_4_5(a.what))()


if __name__ == "__main__":
    main()
