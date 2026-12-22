"""HI-Medium: the two tree recipes, learned on Sep 3-8 (docs/hi_medium_recipe.md). Never reads Sep 12-16.

  python scripts/hi_medium_trees.py singles          leak check: every column alone, Sep 3-11 (stop above 0.10)
  python scripts/hi_medium_trees.py fit tree         repaired tree, 3 seeds, scored after 150, 300 and 600 rounds
  python scripts/hi_medium_trees.py fit partner      the same with the 46 partner columns
  python scripts/hi_medium_trees.py shuffled         20 partner trees on labels in random order, checked on Sep 11
Needs a free computer: the learning table alone takes about 3 GB.
"""

import subprocess
import sys
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mulewatch import db, features, folds, metrics, partners, rings, sealed, trees  # noqa: E402

DATA, RES, MODELS = ROOT / "data" / "hi_medium", ROOT / "docs" / "results", ROOT / "models" / "hi_medium"
PLAN = sealed.HI_MEDIUM
CFG = tomllib.loads((ROOT / "configs" / "release2.toml").read_text(encoding="utf-8"))
T2 = CFG["tree"]["common"] | CFG["tree"]["settings"]["T2"]
P1 = CFG["partner"]["settings"]["P1"]["leave_out"]
COLUMNS = {"tree": list(features.FEATURES),
           "partner": [*features.FEATURES, *(c for g, cs in partners.GROUPS.items() if g != P1 for c in cs)]}
LENGTHS, SEEDS, SHUFFLES = (150, 300, 600), (0, 1, 2), 20
RUNS = RES / "hi_medium_setup_runs.csv"


def git(*a) -> str:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


STATE = {"git_commit": git("rev-parse", "--short", "HEAD"), "uncommitted_code": bool(git("status", "--porcelain", "--", "src", "scripts", "configs"))}


def read(what: str, day: str, columns="*") -> pd.DataFrame:
    PLAN.check(day)
    names = columns if columns == "*" else ", ".join(columns)
    return db.connect(":memory:").execute(f"SELECT {names} FROM read_parquet('{(DATA / f'{what}_{day}.parquet').as_posix()}') ORDER BY {'node_id' if what != 'edges' else 't, row_id'}").df()


def hub_ids() -> set[int]:
    con = db.connect(ROOT / "data" / "hi_medium.duckdb", read_only=True)
    return set(con.execute("SELECT node_id FROM hubs").df()["node_id"].astype(int))


def day_truth(day: str) -> pd.DataFrame:
    """Labels of one learning or set-up day with the reporting tags folds.measure needs."""
    t = read("truth", day)
    if t["label"].isna().any():
        raise sealed.Sealed(f"{day} has empty labels")
    end = pd.Timestamp(day) + pd.Timedelta(days=1)
    con = db.connect(ROOT / "data" / "hi_medium.duckdb", read_only=True)
    links = rings.laundering_links(con, ROOT / "data" / "raw" / "hi_medium" / "HI-Medium_Patterns.txt", until=end)
    links, hubs = links[links["day"] == pd.Timestamp(day)], hub_ids()
    old = links[links["started"] < pd.Timestamp(day)]
    t["label"], t["is_hub"] = t["label"].astype(int), t["node_id"].isin(hubs)
    t["under_way"] = (t["label"] == 1) & t["node_id"].isin(set(old["from_node"]) | set(old["to_node"]))
    t["ring"] = rings.ring_ids(t["node_id"], links, hubs).to_numpy()
    return t


def learning_table(columns: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """The learning rows of Sep 3-8 without hubs, filled day by day into one array (no second copy in memory)."""
    trees.check_columns(columns)
    hubs, labels, keep = hub_ids(), [], {}
    for day in PLAN.days("learn"):
        t = read("truth", day, ["node_id", "label"])
        keep[day] = ~t["node_id"].isin(hubs).to_numpy()
        labels.append(t["label"].to_numpy()[keep[day]].astype("int8"))
    y = np.concatenate(labels)
    x, at = np.empty((len(y), len(columns)), dtype="float64"), 0
    for day in PLAN.days("learn"):
        block = read("rows", day, columns).to_numpy("float64")[keep[day]]
        x[at:at + len(block)] = block
        at += len(block)
    if at != len(y):
        raise ValueError("rows and labels differ")
    return x, y


def params(y, seed: int) -> dict:
    """Exactly trees.fit's parameters for T2 (tests/test_trees.py compares them)."""
    s = {k: v for k, v in T2.items() if k not in ("rounds", "weight")}
    return s | {"objective": "binary", "scale_pos_weight": trees.positive_weight(y, T2["weight"]), "boost_from_average": False, "seed": seed,
                "deterministic": True, "force_row_wise": True, "num_threads": 8, "verbose": -1}


def add_run(row: dict, path=RUNS) -> None:
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    pd.concat([old, pd.DataFrame([row | STATE])], ignore_index=True).to_csv(path, index=False, float_format="%.6g", lineterminator="\n")


def fit(recipe: str) -> None:
    columns = COLUMNS[recipe]
    done = pd.read_csv(RUNS).query("recipe == @recipe")["seed"].unique() if RUNS.exists() else []
    x, y = learning_table(columns)
    print(f"{len(y):,} learning rows, {int(y.sum()):,} positives, {len(columns)} columns, weight {trees.positive_weight(y, T2['weight']):.2f}", flush=True)
    data = lgb.Dataset(x, label=y, feature_name=columns, params={"min_data_in_leaf": T2["min_child_samples"]}, free_raw_data=True).construct()
    del x
    days = {d: (read("rows", d, ["node_id", *columns]), day_truth(d)) for d in PLAN.days("setup")}
    MODELS.mkdir(parents=True, exist_ok=True)
    for seed in (s for s in SEEDS if s not in done):
        t = time.time()
        b = lgb.train(params(y, seed), data, num_boost_round=max(LENGTHS))
        b.save_model(MODELS / f"{recipe}-s{seed}.txt")
        for n in LENGTHS:
            for d, (rows, truth) in days.items():
                s = b.predict(rows[columns].to_numpy("float64"), raw_score=True, num_iteration=n)
                scores = pd.DataFrame({"node_id": rows["node_id"], "day": truth["day"], "score": s})
                db.connect(":memory:").from_df(scores).write_parquet(str(DATA / f"scores_{recipe}-{n}-s{seed}-{d}.parquet"))
                m = folds.measure(truth, scores, draws=0)
                if m["pr_auc"] > CFG["stop"]["leak_pr_auc"]:
                    sys.exit(f"STOP: {recipe} scores {m['pr_auc']:.4f} on {d}")
                add_run({"recipe": recipe, "length": n, "seed": seed, "day": d} | m)
        r = pd.read_csv(RUNS).query("recipe == @recipe and seed == @seed")
        print(recipe, "seed", seed, r.pivot(index="length", columns="day", values="pr_auc").round(4).to_dict("index"), f"{time.time() - t:.0f}s", flush=True)


def singles() -> None:
    out, hit = [], []
    for day in PLAN.days("learn") + PLAN.days("setup"):
        y = read("truth", day, ["node_id", "label"])["label"].to_numpy().astype(int)
        r = read("rows", day)
        for c in trees.ALLOWED:
            v = r[c].to_numpy("float64")
            best = max(metrics.pr_auc(y, np.where(np.isnan(v), -np.inf, s * v)) for s in (1, -1))
            out.append({"day": day, "column": c, "best": best, "base_rate": y.mean()})
            if best > 0.10:
                hit.append((day, c, round(best, 3)))
        print(day, len(y), "accounts,", int(y.sum()), "positives; empty bank bins", int(r["bank_size_bin"].isna().sum()), flush=True)
    t = pd.DataFrame(out)
    t.to_csv(RES / "hi_medium_single_columns.csv", index=False, float_format="%.6g", lineterminator="\n")
    print(t.groupby("column")["best"].max().sort_values(ascending=False).head(6).round(4).to_dict())
    sys.exit(f"STOP: {hit}" if hit else 0)


def shuffled() -> None:
    columns, day = COLUMNS["partner"], PLAN.days("setup")[-1]
    x, y = learning_table(columns)
    rows, truth, out = read("rows", day, ["node_id", *columns]), day_truth(day), []
    for seed in range(SHUFFLES):
        mixed = np.random.default_rng(seed).permutation(y)
        b = lgb.train(params(mixed, seed), lgb.Dataset(x, label=mixed, feature_name=columns, params={"min_data_in_leaf": T2["min_child_samples"]}), num_boost_round=min(LENGTHS))
        out.append(metrics.pr_auc(truth["label"], b.predict(rows[columns].to_numpy("float64"), raw_score=True)))
        add_run({"recipe": "partner", "seed": seed, "day": day, "pr_auc": out[-1], "base_rate": truth["label"].mean()}, RES / "hi_medium_shuffled.csv")
        print(seed, round(out[-1], 5), flush=True)
    print(f"mean {np.mean(out):.5f}, highest {max(out):.5f}, guessing {truth['label'].mean():.5f}")


if __name__ == "__main__":
    if sys.argv[1:] == ["singles"]:
        singles()
    elif sys.argv[1:] == ["shuffled"]:
        shuffled()
    elif len(sys.argv) == 3 and sys.argv[1] == "fit" and sys.argv[2] in COLUMNS:
        fit(sys.argv[2])
    else:
        sys.exit(__doc__)
