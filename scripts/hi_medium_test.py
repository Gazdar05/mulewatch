"""HI-Medium: the one scoring run of the test days Sep 12-16 (docs/hi_medium_recipe.md, docs/hi_medium_opening_checklist.md).

  python scripts/hi_medium_test.py check       is everything frozen and unchanged? Opens nothing
  python scripts/hi_medium_test.py rehearse    the whole run with Sep 9-11 in the place of the test days; every score must
                                               come out as saved
  python scripts/hi_medium_test.py open --yes "Zayyan's own words" [--again "why it crashed before any score"]
`open` needs Zayyan's separate yes. It writes the opening log first, then scores all recipes, and shows numbers only at the
end. It refuses to run a second time once a result exists. Quit Ollama first (the GNN needs the GPU).
"""

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import hi_medium_trees as hm
import pandas as pd

from mulewatch import db, features, metrics, opening, rings, sealed

ROOT, FROZEN, RECIPE = hm.ROOT, hm.ROOT / "docs" / "hi_medium_frozen.json", "docs/hi_medium_recipe.md"
RAW = ROOT / "data" / "raw" / "hi_medium"
CSV, PATTERNS, DB = RAW / "HI-Medium_Trans.csv", RAW / "HI-Medium_Patterns.txt", ROOT / "data" / "hi_medium.duckdb"
REHEARSAL = sealed.Plan(hm.PLAN.learn, hm.PLAN.learn, hm.PLAN.setup)  # its "test days" are the set-up days
CODE = ("src", "scripts", "configs", RECIPE, "docs/hi_medium_frozen.json")


@dataclass(frozen=True)
class Place:
    plan: sealed.Plan
    out: Path        # day files and scores
    results: Path    # the tables of the report


def git(*a) -> str:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def problems(frozen: dict) -> list[str]:
    """Everything that must be unchanged before a test day may be read."""
    from hi_medium_freeze import hub_checksum, sha256

    out = [f"{v['file']} is missing or changed" for r in frozen["recipes"].values() for v in r["seeds"].values()
           if not (ROOT / v["file"]).exists() or sha256(ROOT / v["file"]) != v["sha256"]]
    raw = json.loads((ROOT / "docs" / "hi_medium_manifest.json").read_text(encoding="utf-8"))["files"]
    out += [f"{f.name} is missing or changed" for f in (CSV, PATTERNS) if not f.exists() or sha256(f) != raw[f.name]["sha256"]]
    if hub_checksum(hm.hub_ids()) != frozen["hubs"]["sha256"]:
        out.append("the hub list changed")
    if git("diff", "--name-only", "hi-medium-recipe", "--", RECIPE):
        out.append("the recipe differs from the tag hi-medium-recipe")
    if git("status", "--porcelain", "--", *CODE):
        out.append("code, settings or the freeze are not committed")
    if (frozen["test_days"], frozen["setup_days"]) != (hm.PLAN.days("test"), hm.PLAN.days("setup")):
        out.append("the frozen days differ from the plan")
    sealed.check_sealed(db.connect(DB, read_only=True), hm.PLAN)
    return out


def build(place: Place) -> pd.DataFrame:
    """Features, transfers and labels of the days, one day at a time. Returns the truth of all days with its tags."""
    con = db.connect(DB, read_only=True)
    sealed.tune(con, hm.DATA / "spill", memory="4GB")
    print(f"{opening.unseal(con, CSV, PATTERNS, place.plan):,} transfers with their labels", flush=True)
    for day in place.plan.days("test"):
        t = time.time()
        print(sealed.build_day(con, day, place.plan, place.out), f"{time.time() - t:.0f}s", flush=True)
    links = rings.laundering_links(con, PATTERNS, until=place.plan.end)
    truth = pd.concat([load(place, "truth", d) for d in place.plan.days("test")], ignore_index=True)
    return opening.tag_truth(truth, links, hm.hub_ids())


def day_file(place: Place, what: str, day: str) -> Path:
    """The one place that names the files of this run: rows_<day>, but scores_<recipe>-s<seed>-<day>."""
    return place.out / (f"{what}-{day}.parquet" if what.startswith("scores_") else f"{what}_{day}.parquet")


def load(place: Place, what: str, day: str, columns="*") -> pd.DataFrame:
    """A day file of this run, or one of the days before it."""
    if day in place.plan.days("test"):
        place.plan.check(day)
        path = day_file(place, what, day)
    else:
        return hm.read(what, day, columns)
    names = columns if columns == "*" else ", ".join(columns)
    order = "t, row_id" if what == "edges" else "node_id"
    return db.connect(":memory:").execute(f"SELECT {names} FROM read_parquet('{path.as_posix()}') ORDER BY {order}").df()


def keep(place: Place, recipe: str, seed: str, day: str, scores: pd.DataFrame) -> None:
    db.connect(":memory:").from_df(scores).write_parquet(str(day_file(place, f"scores_{recipe}-s{seed}", day)))


def score_trees(place: Place, frozen: dict) -> None:
    import lightgbm as lgb

    for recipe in ("tree", "partner"):
        f, columns = frozen["recipes"][recipe], hm.COLUMNS[recipe]
        for day in place.plan.days("test"):
            rows = load(place, "rows", day, ["node_id", "day", *columns])
            x = rows[columns].to_numpy("float64")
            for seed, v in f["seeds"].items():
                s = lgb.Booster(model_file=str(ROOT / v["file"])).predict(x, raw_score=True, num_iteration=f["length"])
                keep(place, recipe, seed, day, rows[["node_id", "day"]].assign(score=s))
        print(recipe, "scored", flush=True)


def score_gnn(place: Place, frozen: dict) -> None:
    import hi_medium_gnn as hg
    import torch

    from mulewatch import gnn, gnn_dev, graph, sampling

    hg.gpu()
    f, nets = frozen["recipes"]["gnn"], {}
    for seed, v in f["seeds"].items():
        cfg = hg.config(int(seed))
        if gnn.training_checksum(cfg) != frozen["gnn_training_config_sha256"][seed]:
            sys.exit("STOP: the GNN settings changed")
        # gnn.load_model checks the file and its settings; its weights go into the release 2 network (last layer in 32-bit)
        net = gnn_dev.build_model(cfg)
        net.load_state_dict(gnn.load_model(ROOT / v["file"], cfg, v["sha256"]).state_dict())
        nets[seed] = (net.cuda().eval(), cfg)
    n_nodes = int(db.connect(DB, read_only=True).execute("SELECT count(*) FROM accounts").fetchone()[0])
    for day in place.plan.days("test"):
        edges = pd.concat([load(place, "edges", str(d.date())) for d in pd.date_range(end=day, periods=graph.WINDOW)], ignore_index=True)
        rows = load(place, "rows", day, ["node_id", "day", *features.FEATURES])
        g = sampling.day_graph(edges, rows, frozen["gnn_scaling"], day, rows[["node_id", "day"]], n_nodes=n_nodes, may_be_empty=hg.NEW_BANK)
        for seed, (net, cfg) in nets.items():
            keep(place, "gnn", seed, day, gnn_dev.score(net, g, cfg))
        del edges, rows, g
        print("gnn", day, f"scored, GPU peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)


def all_scores(place: Place, frozen: dict) -> dict:
    return {r: {int(s): pd.concat([load(place, f"scores_{r}-s{s}", d) for d in place.plan.days("test")], ignore_index=True)
                for s in f["seeds"]} for r, f in frozen["recipes"].items()}


def run(place: Place, frozen: dict) -> tuple[pd.DataFrame, dict, dict]:
    place.out.mkdir(parents=True, exist_ok=True)
    truth = build(place)
    score_trees(place, frozen)
    score_gnn(place, frozen)
    scores = all_scores(place, frozen)
    cutoffs = {r: {int(s): v["f1_cutoff"] for s, v in f["seeds"].items()} for r, f in frozen["recipes"].items()}
    return truth, scores, opening.report(truth, scores, cutoffs, draws=metrics.DRAWS)


def save(place: Place, tables: dict) -> None:
    place.results.mkdir(parents=True, exist_ok=True)
    for name in ("runs", "ranges", "differences"):
        tables[name].to_csv(place.results / f"hi_medium_test_{name}.csv", index=False, float_format="%.6g", lineterminator="\n")
    (place.results / "hi_medium_test_headline.json").write_text(json.dumps(tables["headline"], indent=2) + "\n", encoding="utf-8", newline="\n")


def score_gap(scores: pd.DataFrame, saved: pd.DataFrame, day: str) -> float:
    """The largest difference on one day. Not the same accounts, or no accounts at all, counts as infinitely far apart.
    The day is compared as a date: DataFrame.query("day == @day") with a text finds no row, without saying so."""
    a = scores[scores["day"] == pd.Timestamp(day)].reset_index(drop=True)
    b = saved.reset_index(drop=True)
    if a.empty or not a["node_id"].equals(b["node_id"]) or a["score"].isna().any() or b["score"].isna().any():
        return float("inf")
    return float((a["score"] - b["score"]).abs().max())


def rehearse(frozen: dict) -> int:
    """Sep 9-11 in the place of the test days, from the raw file to the tables, against what is already saved."""
    out = hm.DATA / "rehearsal"
    out.mkdir(parents=True, exist_ok=True)
    log = out / "log.md"
    log.write_text("- rehearsal on set-up days; this is not the opening log\n", encoding="utf-8")
    place = Place(replace(REHEARSAL, opening_log=str(log)), out, out)
    truth, scores, tables = run(place, frozen)
    save(place, tables)
    ok, lines = True, []
    for day in place.plan.days("test"):
        for what in ("rows", "edges", "truth"):
            same = load(place, what, day).equals(hm.read(what, day))
            ok &= same
            lines.append({"check": f"{what} {day}", "same": same, "largest_difference": ""})
        want = hm.day_truth(day).reset_index(drop=True)
        got = truth[truth["day"] == day].reset_index(drop=True)
        same = got[["node_id", "label", "is_hub", "under_way", "listed"]].equals(want[["node_id", "label", "is_hub", "under_way", "listed"]])
        ok &= same
        lines.append({"check": f"labels and tags {day}", "same": same, "largest_difference": ""})
    from hi_medium_freeze import saved_scores

    logged = pd.read_csv(hm.RUNS)
    for r, f in frozen["recipes"].items():
        for s in f["seeds"]:
            for day in place.plan.days("test"):
                gap = score_gap(scores[r][int(s)], saved_scores(r, f["length"], int(s), day), day)
                pick = lambda t: t[(t["recipe"] == r) & (t["seed"] == int(s)) & (t["day"] == day)]
                want = pick(logged[logged["length"] == f["length"]])["pr_auc"].item()
                got = pick(tables["runs"])["pr_auc"].item()
                same = gap == 0 and abs(got - want) <= 1e-5
                ok &= same
                lines.append({"check": f"{r} seed {s} {day}: PR-AUC {got:.6f}, logged {want:.6f}", "same": same, "largest_difference": gap})
    table = pd.DataFrame(lines)
    table.to_csv(hm.RES / "hi_medium_rehearsal.csv", index=False, lineterminator="\n")
    print(table.to_string(index=False))
    print("REHEARSAL: " + ("everything is the same" if ok else "DIFFERENT"))
    return int(not ok)


def open_test_days(frozen: dict, words: str, again: str | None) -> int:
    log, done = Path(hm.PLAN.opening_log), hm.RES / "hi_medium_test_runs.csv"
    if len(words.strip()) < 10:
        sys.exit("--yes needs Zayyan's own words")
    if done.exists():
        sys.exit("the test days were already scored: there is no second opening")
    if log.exists() and not again:
        sys.exit("the opening is already logged. If it crashed before any score was shown, give the reason with --again")
    if again and not log.exists():
        sys.exit("--again is only for a run that was already logged")
    if again:
        first = next(line for line in log.read_text(encoding="utf-8").splitlines() if line.startswith("- ")).split("commit ")[1].split()[0]
        if git("diff", "--name-only", first, "--", *CODE):
            sys.exit(f"the code changed since the logged run ({first}): only the same code may run again")
    text = log.read_text(encoding="utf-8") if log.exists() else "# Openings of the HI-Medium test days (Sep 12-16)\n\n"
    text += f"- {datetime.now():%Y-%m-%d %H:%M} | commit {git('rev-parse', '--short', 'HEAD')} | {'again, ' + again if again else 'opened'} | Zayyan: {words.strip()}\n"
    log.write_text(text, encoding="utf-8", newline="\n")
    place = Place(hm.PLAN, hm.DATA / "test", hm.RES)
    _, _, tables = run(place, frozen)
    save(place, tables)
    top = tables["runs"]["pr_auc"].max()
    if top > hm.CFG["stop"]["leak_pr_auc"]:
        print(f"STOP LINE: a PR-AUC of {top:.3f} is a finding to explain, not a result")
    print(tables["ranges"].round(4).to_string(index=False), tables["differences"].round(4).to_string(index=False), tables["headline"], sep="\n")
    return 0


def stay_awake() -> None:
    """The run takes over an hour: Windows may not fall asleep until this process ends."""
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("check", "rehearse", "open"))
    p.add_argument("--yes", default="")
    p.add_argument("--again")
    a = p.parse_args()
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    found = problems(frozen)
    print("\n".join(f"PROBLEM: {x}" for x in found) or "everything is frozen and unchanged", flush=True)
    if a.what == "check" or found:
        return int(bool(found))
    stay_awake()
    return rehearse(frozen) if a.what == "rehearse" else open_test_days(frozen, a.yes, a.again)


if __name__ == "__main__":
    sys.exit(main())
