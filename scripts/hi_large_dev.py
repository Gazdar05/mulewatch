"""HI-Large development with the partner tree, in the order of docs/hi_large_recipe.md. Aug 8 - Sep 18 only.

  python scripts/hi_large_dev.py prepare     labels with reporting tags, rings and hubs for the scored days
  python scripts/hi_large_dev.py singles     leak check: every column alone (stop above 0.10)
  python scripts/hi_large_dev.py lengths     row 1: learn from the last 6, 7 or 14 days
  python scripts/hi_large_dev.py shuffled    20 trees on labels in random order against 20 scores that never saw a label
  python scripts/hi_large_dev.py retrain     row 2: never, weekly or daily, at delays of 0, 1, 3 and 7 days
  python scripts/hi_large_dev.py alerts      labels known only for alerted accounts
  python scripts/hi_large_dev.py confirm     Sep 12-18, once, after the choices above
Every model and score table is saved, so a stopped run continues. Results: docs/results/hi_large_*.csv
"""

import json
import sys
import time
import tomllib

import lightgbm as lgb
import numpy as np
import pandas as pd

import hi_large as hl
import hi_medium_trees as hm
from mulewatch import db, folds, graph, large_dev, metrics, rings, rolling, sealed, trees

CFG = tomllib.loads((hl.ROOT / "configs" / "release3.toml").read_text(encoding="utf-8"))
OUT, RES, MODELS, PLAN = hl.OUT, hl.ROOT / "docs" / "results", hl.ROOT / "models" / "hi_large", sealed.HI_LARGE
COLUMNS, ROUNDS, SEEDS, GAIN = hm.COLUMNS["partner"], CFG["tree"]["rounds"], CFG["tree"]["seeds"], CFG["rules"]["gain"]
CHECK = [d for w in CFG["days"]["choose"] for d in large_dev.span(*w)]
CONFIRM = large_dev.span(*CFG["days"]["confirm"])
FIRST, DELAY = CFG["days"]["develop"][0], CFG["rules"]["final_delay"]
RUNS, CHOICES = RES / "hi_large_dev_runs.csv", RES / "hi_large_choices.json"
FULL_UNTIL = "2022-08-13"  # the first full investigation of the "alerts" version


def read(what: str, day: str, columns="*") -> pd.DataFrame:
    PLAN.check(day)
    names = columns if columns == "*" else ", ".join(columns)
    order = "t, row_id" if what == "edges" else "node_id"
    return db.connect(":memory:").execute(f"SELECT {names} FROM read_parquet('{(OUT / f'{what}_{day}.parquet').as_posix()}') ORDER BY {order}").df()


def load(path) -> pd.DataFrame:
    return db.connect(":memory:").execute(f"SELECT * FROM read_parquet('{path.as_posix()}')").df()


def save(frame: pd.DataFrame, path) -> None:
    part = path.with_suffix(".part")
    db.connect(":memory:").from_df(frame).write_parquet(str(part))
    part.replace(path)


def busy() -> pd.DataFrame:
    return load(OUT / "busy.parquet")


def choice(name: str, value=None):
    c = json.loads(CHOICES.read_text(encoding="utf-8")) if CHOICES.exists() else {}
    if value is not None:
        c[name] = value
        CHOICES.write_text(json.dumps(c, indent=2) + "\n", encoding="utf-8", newline="\n")
    if name not in c:
        sys.exit(f"STOP: {name} is not chosen yet")
    return c[name]


# ---------------------------------------------------------------- labels with reporting tags

def prepare() -> None:
    con = db.connect(hl.DB, read_only=True)
    sealed.tune(con, OUT / "spill", memory="4GB")
    b = con.execute("SELECT from_node AS node_id, CAST(ts AS DATE)::TIMESTAMP AS day, count(*) AS n FROM transaction_labels "
                    f"WHERE from_node <> to_node AND ts < TIMESTAMP '{PLAN.learned_before}' GROUP BY 1, 2 HAVING count(*) > {folds.HUB_SENT_A_DAY} ORDER BY 2, 1").df()
    save(b, OUT / "busy.parquet")
    links = rings.laundering_links(con, hl.RAW / "HI-Large_Patterns.txt", until=PLAN.learned_before)
    con.close()
    for name, days in (("check", CHECK), ("confirm", CONFIRM)):
        hubs = large_dev.hubs_until(b, days[-1])
        of_days = links[links["day"].isin(pd.to_datetime(days))]
        nodes = np.unique(np.concatenate([read("truth", d, ["node_id"])["node_id"].to_numpy() for d in days]))
        ring = pd.Series(rings.ring_ids(nodes, of_days, hubs).to_numpy(), index=nodes)
        members = set(of_days["from_node"]) | set(of_days["to_node"])
        sizes = ring[ring.index.isin(members - hubs)].value_counts()
        print(f"{name}: {len(hubs)} hubs, {len(of_days):,} laundering transfers, {len(sizes):,} rings, largest {sizes.head(5).tolist()} of {int(sizes.sum()):,} accounts", flush=True)
        for d in days:
            t, old = read("truth", d), of_days[(of_days["day"] == pd.Timestamp(d)) & (of_days["started"] < pd.Timestamp(d))]
            if t["label"].isna().any():
                raise sealed.Sealed(f"{d} has empty labels")
            t["label"], t["is_hub"] = t["label"].astype(int), t["node_id"].isin(hubs)
            t["under_way"] = (t["label"] == 1) & t["node_id"].isin(set(old["from_node"]) | set(old["to_node"]))
            t["ring"] = ring.loc[t["node_id"]].to_numpy()
            save(t, OUT / f"tagged_{d}.parquet")


def tagged(day: str) -> pd.DataFrame:
    PLAN.check(day)
    return load(OUT / f"tagged_{day}.parquet")


def singles() -> int:
    out = []
    for day in PLAN.days("learn"):
        y, r = read("truth", day, ["label"])["label"].to_numpy().astype(int), read("rows", day)
        for c in trees.ALLOWED:
            v = r[c].to_numpy("float64")
            out.append({"day": day, "column": c, "best": max(metrics.pr_auc(y, np.where(np.isnan(v), -np.inf, s * v)) for s in (1, -1)), "base_rate": y.mean()})
        print(day, f"{len(y):,} accounts, {int(y.sum()):,} positives, highest column {max(o['best'] for o in out[-len(trees.ALLOWED):]):.4f}", flush=True)
    t = pd.DataFrame(out)
    t.to_csv(RES / "hi_large_single_columns.csv", index=False, float_format="%.6g", lineterminator="\n")
    print(t.groupby("column")["best"].max().sort_values(ascending=False).head(6).round(4).to_dict())
    bad = t[t["best"] > CFG["rules"]["single_column"]]
    print("STOP: " + bad.to_string() if len(bad) else "no column alone above the line")
    return int(len(bad) > 0)


# ---------------------------------------------------------------- models

def window(until: str, length: int) -> list[str]:
    return rolling.learning_days(str((pd.Timestamp(until) + pd.Timedelta(days=1)).date()), 0, length, FIRST)


def name_of(until: str, length: int, labels: str = "all") -> str:
    return f"partner-L{length}-{until}" + ("" if labels == "all" else f"-{labels}")


def learning_rows(until: str, length: int, labels: str = "all") -> tuple[list, np.ndarray]:
    """(pieces for LightGBM, labels), hubs left out."""
    days, hubs, keep, ys = window(until, length), large_dev.hubs_until(busy(), until), [], []
    for d in days:
        t = read("truth", d, ["node_id", "label"])
        if t["label"].isna().any():
            raise sealed.Sealed(f"{d} has empty labels")
        y = t["label"].to_numpy().astype("int8")
        if labels == "alerts" and d > FULL_UNTIL:
            s = load(score_path(name_of(FULL_UNTIL, 6), 0, d))
            if not np.array_equal(s["node_id"], t["node_id"]):
                raise ValueError("other accounts")
            on_list = np.zeros(len(s), dtype=bool)
            on_list[np.argsort(-s["score"].to_numpy(), kind="stable")[:folds.scaled_budget(len(s), 50)]] = True  # exactly the budget, also with ties
            y = rolling.labels_from_alerts(y, on_list)[1]
        k = ~t["node_id"].isin(hubs).to_numpy()
        keep.append(k)
        ys.append(y[k])

    def day_rows(i):
        r = read("rows", days[i], ["node_id", *COLUMNS])
        return r[COLUMNS].to_numpy("float64")[keep[i]]

    return large_dev.pieces([int(k.sum()) for k in keep], day_rows), np.concatenate(ys)


def score_path(name: str, seed: int, day: str):
    return OUT / f"scores_{name}-s{seed}-{day}.parquet"


def add_run(row: dict, path=None) -> None:
    hm.add_run(row, path or RUNS)


def fit_and_score(until: str, length: int, seeds, days: list[str], labels: str = "all", measure: bool = True) -> None:
    """Train (or load) the models that stop learning on `until`, and score `days`. Finished parts are skipped. No days: only train."""
    if days and min(days) <= until:
        raise trees.NotAllowed(f"a model that learned until {until} may not score {min(days)}")
    name, data, y = name_of(until, length, labels), None, None
    MODELS.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        path, t = MODELS / f"{name}-s{seed}.txt", time.time()
        if not path.exists():
            if data is None:
                x, y = learning_rows(until, length, labels)
                data = lgb.Dataset(x, label=y, feature_name=COLUMNS, params={"min_data_in_leaf": hm.T2["min_child_samples"]}, free_raw_data=True).construct()
                print(f"{name}: {len(y):,} learning rows, {int(y.sum()):,} positives, read in {time.time() - t:.0f}s", flush=True)
            b = lgb.train(hm.params(y, seed), data, num_boost_round=ROUNDS)
            b.save_model(path.with_suffix(".part"))
            path.with_suffix(".part").replace(path)
        b, done = lgb.Booster(model_file=str(path)), {}
        seen = pd.read_csv(RUNS, dtype={"day": str}) if RUNS.exists() else pd.DataFrame(columns=["model", "seed", "day"])
        logged = set(seen[(seen["model"] == name) & (seen["seed"] == seed)]["day"])
        for d in days:
            if not score_path(name, seed, d).exists():
                r = read("rows", d, ["node_id", *COLUMNS])
                s = pd.DataFrame({"node_id": r["node_id"], "day": pd.Timestamp(d), "score": b.predict(r[COLUMNS].to_numpy("float64"), raw_score=True, num_threads=8)})
                save(s, score_path(name, seed, d))
            if measure and d not in logged:
                m = folds.measure(tagged(d), load(score_path(name, seed, d)), draws=0)
                add_run({"model": name, "learned_until": until, "length": length, "labels": labels, "seed": seed, "day": d} | m)
                done[d] = round(m["pr_auc"], 4)
                if m["pr_auc"] > CFG["rules"]["leak_pr_auc"]:
                    sys.exit(f"STOP: {name} scores {m['pr_auc']:.4f} on {d}")
        print(name, "seed", seed, done, f"{time.time() - t:.0f}s", flush=True)


def runs() -> pd.DataFrame:
    return pd.read_csv(RUNS, dtype={"day": str})


def schedule(length: int, how: str, delay: int, seeds=(0,), labels: str = "all", days=None) -> pd.DataFrame:
    """The logged rows of one way of working: for every scored day the model that would have been in use."""
    days = days or CHECK
    want = pd.DataFrame([(name_of(large_dev.learned_until(d, days, how, delay), length, labels), s, d) for d in days for s in seeds], columns=["model", "seed", "day"])
    got = want.merge(runs(), on=["model", "seed", "day"], how="left", validate="one_to_one")
    if got["pr_auc"].isna().any():
        raise ValueError(f"{how} at a delay of {delay}: a score is missing")
    return got


def compare(recipes: dict, days: list[str], pairs: list, path) -> pd.DataFrame:
    """recipes: {name: function(day) -> list of score tables}. Saves levels and differences with ring-based ranges."""
    seen = large_dev.ranges({r: (lambda i, f=f: f(days[i])) for r, f in recipes.items()}, lambda i: tagged(days[i])[["node_id", "day", "label", "ring"]], len(days), CFG["rules"]["draws"])
    parts = [large_dev.level(seen, r).rename(columns={"pr_auc": "value"}).assign(what=r) for r in recipes]
    parts += [large_dev.difference(seen, a, b).rename(columns={"difference": "value"}).assign(what=f"{a} minus {b}") for a, b in pairs]
    t = pd.concat(parts, ignore_index=True)[["what", "day", "value", "low", "high"]]
    t.to_csv(path, index=False, float_format="%.6g", lineterminator="\n")
    print(t[t["day"] == "all days"].round(4).to_string(index=False), flush=True)
    return t


def scored(length: int, how: str, delay: int, seeds, labels: str = "all", days=None):
    days = days or CHECK
    return lambda d: [load(score_path(name_of(large_dev.learned_until(d, days, how, delay), length, labels), s, d)) for s in seeds]


# ---------------------------------------------------------------- the questions, in order

def lengths() -> None:
    for length in CFG["tree"]["learning_days"]:
        for week in CFG["days"]["choose"]:
            fit_and_score(large_dev.learned_until(week[0], CHECK, "weekly", DELAY), length, SEEDS, large_dev.span(*week))
    means = {n: float(schedule(n, "weekly", DELAY, SEEDS)["pr_auc"].mean()) for n in CFG["tree"]["learning_days"]}
    best = choice("learning_days", large_dev.simplest(means, GAIN))
    print("means", {k: round(v, 4) for k, v in means.items()}, "-> learn from", best, "days", flush=True)
    names = {f"{n} days": scored(n, "weekly", DELAY, SEEDS) for n in means}
    compare(names, CHECK, [("7 days", "6 days"), ("14 days", "6 days"), ("14 days", "7 days")], RES / "hi_large_lengths.csv")


def retrain() -> None:
    length = choice("learning_days")
    for until, days in large_dev.models_needed(CHECK, CFG["tree"]["retrain"], CFG["tree"]["delays"]).items():
        fit_and_score(until, length, (0,), days)
    rows = [{"how": h, "delay": n, "pr_auc": schedule(length, h, n)["pr_auc"].mean(), "precision_50_per_10k": schedule(length, h, n)["precision_50_per_10k"].mean(),
             "recall_50_per_10k": schedule(length, h, n)["recall_50_per_10k"].mean()} for n in CFG["tree"]["delays"] for h in CFG["tree"]["retrain"]]
    t = pd.DataFrame(rows)
    t.to_csv(RES / "hi_large_retraining.csv", index=False, float_format="%.6g", lineterminator="\n")
    print(t.round(4).to_string(index=False), flush=True)
    how = choice("retrain", large_dev.simplest(dict(t[t["delay"] == DELAY][["how", "pr_auc"]].itertuples(index=False)), GAIN))
    print("at a delay of", DELAY, "days ->", how, flush=True)
    for h in {"never", how}:
        for until, days in large_dev.models_needed(CHECK, (h,), (DELAY,)).items():
            fit_and_score(until, length, SEEDS, days)
    names = {h: scored(length, h, DELAY, SEEDS if h in ("never", how) else (0,)) for h in CFG["tree"]["retrain"]}
    pairs = [(how, "never")] if how != "never" else [("weekly", "never"), ("daily", "never")]
    if how == "never":  # nothing was picked: compare seed 0 with seed 0
        names = {h: scored(length, h, DELAY, (0,)) for h in CFG["tree"]["retrain"]}
    compare(names, CHECK, pairs, RES / "hi_large_retraining_ranges.csv")


def alerts() -> None:
    length = choice("learning_days")
    fit_and_score(FULL_UNTIL, 6, (0,), large_dev.span("2022-08-14", "2022-08-28"), measure=False)
    for week in CFG["days"]["choose"]:
        fit_and_score(large_dev.learned_until(week[0], CHECK, "weekly", DELAY), length, (0,), large_dev.span(*week), labels="alerts")
    compare({"labels of all accounts": scored(length, "weekly", DELAY, (0,)), "labels of alerted accounts": scored(length, "weekly", DELAY, (0,), "alerts")},
            CHECK, [("labels of alerted accounts", "labels of all accounts")], RES / "hi_large_alert_labels.csv")


def shuffled() -> int:
    length, day, path = choice("learning_days"), CHECK[-1], RES / "hi_large_shuffled.csv"
    until = large_dev.learned_until(day, CHECK, "weekly", DELAY)
    truth, rows = tagged(day), read("rows", day, ["node_id", *COLUMNS])
    y_day, x_day = truth["label"].to_numpy(), rows[COLUMNS].to_numpy("float64")
    if not np.array_equal(truth["node_id"], rows["node_id"]):
        raise ValueError("other accounts")
    done = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["kind", "seed"])
    z = np.nan_to_num(np.column_stack([(v - np.nanmean(v)) / (np.nanstd(v) or 1.0) for v in (graph._signed_log(x_day[:, i]) for i in range(len(COLUMNS)))]))
    for seed in set(range(CFG["rules"]["shuffles"])) - set(done[done["kind"] == "untrained"]["seed"]):
        w = np.random.default_rng(1000 + seed).normal(size=len(COLUMNS))
        add_run({"kind": "untrained", "seed": seed, "day": day, "pr_auc": metrics.pr_auc(y_day, z @ w), "base_rate": y_day.mean()}, path)
    data = None
    for seed in sorted(set(range(CFG["rules"]["shuffles"])) - set(done[done["kind"] == "shuffled"]["seed"])):
        t = time.time()
        if data is None:
            x, y = learning_rows(until, length)
            data = lgb.Dataset(x, label=y, feature_name=COLUMNS, params={"min_data_in_leaf": hm.T2["min_child_samples"]}, free_raw_data=True).construct()
        mixed = np.random.default_rng(seed).permutation(y)
        data.set_label(mixed)
        b = lgb.train(hm.params(mixed, seed), data, num_boost_round=ROUNDS)
        add_run({"kind": "shuffled", "seed": seed, "day": day, "pr_auc": metrics.pr_auc(y_day, b.predict(x_day, raw_score=True, num_threads=8)), "base_rate": y_day.mean()}, path)
        print("shuffled", seed, f"{time.time() - t:.0f}s", flush=True)
    r = pd.read_csv(path)
    real = schedule(length, "weekly", DELAY, SEEDS).query("day == @day")["pr_auc"].min()
    v = large_dev.shuffled_line(real, r[r["kind"] == "shuffled"]["pr_auc"], r[r["kind"] == "untrained"]["pr_auc"], CFG["rules"]["shuffles"])
    choice("shuffled_labels", {k: (bool(x) if isinstance(x, (bool, np.bool_)) else float(x)) for k, x in v.items()} | {"base_rate": float(y_day.mean())})
    print(v, "PASS" if v["passed"] else "FAIL", flush=True)
    return int(not v["passed"])


def confirm() -> None:
    length, how = choice("learning_days"), choice("retrain")
    for until, days in large_dev.models_needed(CONFIRM, (how,), (DELAY,)).items():
        fit_and_score(until, length, SEEDS, days)
    if length != 6:  # the control of the final test learns from 6 days
        for until, days in large_dev.models_needed(CONFIRM, ("never",), (DELAY,)).items():
            fit_and_score(until, 6, SEEDS, days)
    recipes = {"chosen": scored(length, how, DELAY, SEEDS, days=CONFIRM)} | ({"6 days": scored(6, "never", DELAY, SEEDS, days=CONFIRM)} if length != 6 else {})
    compare(recipes, CONFIRM, [("chosen", "6 days")] if length != 6 else [], RES / "hi_large_confirm.csv")


if __name__ == "__main__":
    todo = {"prepare": prepare, "singles": singles, "lengths": lengths, "shuffled": shuffled, "retrain": retrain, "alerts": alerts, "confirm": confirm}
    if len(sys.argv) != 2 or sys.argv[1] not in todo:
        sys.exit(__doc__)
    sys.exit(todo[sys.argv[1]]())
