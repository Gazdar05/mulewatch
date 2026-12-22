"""HI-Medium step 5: choose the training lengths and F1 cut-offs on Sep 9-11 and freeze everything the test needs.

  python scripts/hi_medium_freeze.py freeze     docs/hi_medium_frozen.json: lengths, cut-offs, model checksums, scaling
  python scripts/hi_medium_freeze.py compare    set-up comparison of the three recipes with ranges (not a result)
Rules: docs/hi_medium_recipe.md and src/mulewatch/setup_days.py. Never reads Sep 12-16. An existing freeze is not overwritten.
"""

import hashlib
import json
import sys

import pandas as pd

import hi_medium_trees as hm
from mulewatch import db, folds, gnn, metrics, opening, setup_days

FROZEN = hm.ROOT / "docs" / "hi_medium_frozen.json"
SETUP = hm.PLAN.days("setup")
SUFFIX = {"tree": "{recipe}-s{seed}.txt", "partner": "{recipe}-s{seed}.txt", "gnn": "{recipe}-{length}-s{seed}.pt"}


def sha256(path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def hub_checksum(hubs) -> str:
    return hashlib.sha256(",".join(map(str, sorted(hubs))).encode()).hexdigest()


def saved_scores(recipe: str, length: int, seed: int, day: str) -> pd.DataFrame:
    hm.PLAN.check(day)
    path = hm.DATA / f"scores_{recipe}-{length}-s{seed}-{day}.parquet"
    return db.connect(":memory:").execute(f"SELECT * FROM read_parquet('{path.as_posix()}') ORDER BY node_id").df()


def scaling_of_learning_rows() -> dict:
    """The GNN's scaling, computed as in hi_medium_gnn.build. Only the numbers are kept, not a row."""
    import numpy as np

    from mulewatch import gnn_dev

    hubs, learn = hm.hub_ids(), hm.PLAN.days("learn")
    keep = {d: ~hm.read("truth", d, ["node_id"])["node_id"].isin(hubs).to_numpy() for d in learn}
    return gnn_dev.scaling_by_column(lambda c: np.concatenate([hm.read("rows", d, [c])[c].to_numpy("float64")[keep[d]] for d in learn]))


def freeze() -> None:
    if FROZEN.exists():
        sys.exit(f"{FROZEN.name} exists: the freeze is made once")
    import hi_medium_gnn as hg

    runs = pd.read_csv(hm.RUNS)
    if runs["pr_auc"].max() > hm.CFG["stop"]["leak_pr_auc"]:
        sys.exit("STOP: a set-up score is above the stop line")
    truth = {d: hm.day_truth(d) for d in SETUP}
    together, recipes = pd.concat(truth.values(), ignore_index=True), {}
    for recipe in opening.RECIPES:
        mine = runs[runs["recipe"] == recipe]
        if sorted(mine["seed"].unique()) != [0, 1, 2] or sorted(mine["day"].unique()) != SETUP:
            sys.exit(f"{recipe}: runs are missing")
        length, seeds = setup_days.choose_length(mine), {}
        for seed in (0, 1, 2):
            scores = {d: saved_scores(recipe, length, seed, d) for d in SETUP}
            for d, s in scores.items():  # the logged number belongs to the saved scores
                logged = mine.query("length == @length and seed == @seed and day == @d")["pr_auc"].item()
                again = folds.measure(truth[d], s, draws=0)["pr_auc"]
                if abs(again - logged) > 1e-5:
                    sys.exit(f"STOP: {recipe} seed {seed} {d}: saved scores give {again:.6f}, the log says {logged:.6f}")
            f1, cutoff = setup_days.f1_cutoff(together, pd.concat(scores.values(), ignore_index=True))
            name = SUFFIX[recipe].format(recipe=recipe, seed=seed, length=length)
            seeds[str(seed)] = {"file": f"models/hi_medium/{name}", "sha256": sha256(hm.MODELS / name), "f1_cutoff": cutoff, "f1_on_setup_days": f1}
        recipes[recipe] = {"length": length, "mean_pr_auc_by_length": mine.groupby("length")["pr_auc"].mean().round(6).to_dict(), "seeds": seeds}
        print(recipe, "length", length, {s: round(v["f1_cutoff"], 4) for s, v in seeds.items()}, flush=True)
    config = {str(s): gnn.training_checksum(hg.config(s)) for s in (0, 1, 2)}
    FROZEN.write_text(json.dumps({
        "note": "Chosen on Sep 9-11 only, before any test label was read. Nothing here changes any more.",
        "learned_on": list(hm.PLAN.learn), "setup_days": SETUP, "test_days": hm.PLAN.days("test"), "recipes": recipes,
        "gnn_training_config_sha256": config, "gnn_scaling": scaling_of_learning_rows(),
        "hubs": {"count": len(hm.hub_ids()), "sha256": hub_checksum(hm.hub_ids())}, "made_at_commit": hm.STATE["git_commit"],
    }, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("written", FROZEN.name)


def compare_recipes() -> None:
    """The three recipes on Sep 9-11 at their chosen lengths. These days chose the lengths and cut-offs, so this is not a result."""
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))["recipes"]
    con = db.connect(hm.ROOT / "data" / "hi_medium.duckdb", read_only=True)
    from mulewatch import rings

    links = rings.laundering_links(con, hm.ROOT / "data" / "raw" / "hi_medium" / "HI-Medium_Patterns.txt", until=hm.PLAN.test[0])
    truth = opening.tag_truth(pd.concat([hm.read("truth", d) for d in SETUP], ignore_index=True), links, hm.hub_ids())
    scores = {r: {int(s): pd.concat([saved_scores(r, v["length"], int(s), d) for d in SETUP], ignore_index=True) for s in v["seeds"]} for r, v in frozen.items()}
    out = opening.report(truth, scores, {r: {int(s): x["f1_cutoff"] for s, x in v["seeds"].items()} for r, v in frozen.items()}, draws=metrics.DRAWS)
    for name in ("runs", "ranges", "differences"):
        out[name].to_csv(hm.RES / f"hi_medium_setup_{name if name != 'runs' else 'report'}.csv", index=False, float_format="%.6g", lineterminator="\n")
    print(out["ranges"].round(4).to_string(index=False), out["differences"].round(4).to_string(index=False), sep="\n")
    print("the headline rule would say (set-up days, NOT a result):", out["headline"])


if __name__ == "__main__":
    todo = {"freeze": freeze, "compare": compare_recipes}
    if len(sys.argv) != 2 or sys.argv[1] not in todo:
        sys.exit(__doc__)
    todo[sys.argv[1]]()
