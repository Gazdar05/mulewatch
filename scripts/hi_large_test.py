"""HI-Large: freeze, rehearse and (only with a separate yes) open sealed test A, Sep 26 - Oct 16 (docs/hi_large_recipe.md).

  python scripts/hi_large_test.py train       the final trees, learned until Sep 18 (the GNN: scripts/hi_large_gnn.py build/fit final)
  python scripts/hi_large_test.py freeze      docs/hi_large_frozen.json: files, checksums, scaling, cut-offs. Made once
  python scripts/hi_large_test.py check       is everything frozen and unchanged? Opens nothing
  python scripts/hi_large_test.py rehearse    the whole run on Sep 12-18 with that week's development models in the place of the
                                              final ones; every input and score must come out as saved
  python scripts/hi_large_test.py open --yes "Zayyan's own words" [--again "why it crashed before any score"]
`open` needs Zayyan's separate yes, which has NOT been given. Test B (Oct 24 - Nov 4) is in no plan and cannot be opened here.
"""

import argparse
import json
import sys
import time
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import hi_large as hl
import hi_large_dev as dev
import hi_large_gnn as lg
import hi_medium_gnn as hg
from hi_medium_freeze import hub_checksum, sha256
from hi_medium_test import score_gap, stay_awake
from mulewatch import blend, cases, db, features, folds, gnn, gnn_dev, graph, large_dev, large_opening, opening, rings, sampling, sealed

PLAN, FROZEN = sealed.HI_LARGE, hl.ROOT / "docs" / "hi_large_frozen.json"
CSV, PATTERNS = hl.RAW / "HI-Large_Trans.csv", hl.RAW / "HI-Large_Patterns.txt"
CODE = ("src", "scripts", "configs", hl.RECIPE, "docs/hi_large_frozen.json")
REHEARSAL = replace(PLAN, learn=(PLAN.learn[0], dev.CHECK[-1]), test=(dev.CONFIRM[0], dev.CONFIRM[-1]), result="")
FINAL_UNTIL, CONTROL_LENGTH = PLAN.learn[1], 6


@dataclass(frozen=True)
class Place:
    plan: sealed.Plan
    out: Path      # day files and scores
    results: Path  # the tables of the report


# ---------------------------------------------------------------- the freeze

def recipes_of(length: int) -> dict[str, list[str]]:
    """{recipe: its parts}, in the order of the headline rule."""
    return {"control": [f"partner-L{CONTROL_LENGTH}"], "average": [f"partner-L{length}", f"gnn-L{length}"]}


def part(name: str, until: str) -> dict:
    """Files, checksums and settings of one kind of model."""
    kind, length = name.split("-L")
    ending = "pt" if kind == "gnn" else "txt"
    files = {str(s): dev.MODELS / f"{name}-{until}-s{s}.{ending}" for s in dev.SEEDS}
    out = {"learned_from": dev.window(until, int(length)), "seeds": {s: {"file": f.relative_to(dev.MODELS.parent.parent).as_posix(), "sha256": sha256(f)} for s, f in files.items()}}
    if kind == "gnn":
        learn, hubs = out["learned_from"], large_dev.hubs_until(dev.busy(), until)
        keep = {d: ~dev.read("truth", d, ["node_id"])["node_id"].isin(hubs).to_numpy() for d in learn}
        out["scaling"] = gnn_dev.scaling_by_column(lambda c: np.concatenate([dev.read("rows", d, [c])[c].to_numpy("float64")[keep[d]] for d in learn]))
        out["training_config_sha256"] = {str(s): gnn.training_checksum(hg.config(s)) for s in dev.SEEDS}
    return out


def saved_list(parts: list[str], day: str, days: list[str]) -> pd.DataFrame:
    """A recipe's one list on a development day, from the models that scored it then (weekly, a delay of 7 days)."""
    until = large_dev.learned_until(day, days, "weekly", dev.DELAY)
    return blend.average({p: [dev.load(dev.score_path(f"{p}-{until}", s, day)) for s in dev.SEEDS] for p in parts})


def frozen_of(until: str) -> dict:
    recipes = recipes_of(dev.choice("learning_days"))
    cutoffs = {}
    for r, parts in recipes.items():
        days = [(dev.tagged(d), saved_list(parts, d, dev.CHECK)) for d in dev.CHECK]
        joined = [t[["node_id", "label"]].merge(s[["node_id", "score"]], on="node_id", validate="one_to_one") for t, s in days]
        f1, cutoffs[r] = large_opening.f1_cutoff([(j["label"].to_numpy(), j["score"].to_numpy()) for j in joined])
        print(r, "F1 on Aug 29 - Sep 11", round(f1, 4), "cut-off", round(cutoffs[r], 4), flush=True)
    hubs = large_dev.hubs_until(dev.busy(), until)
    return {"note": "Chosen on development days only, before any label of the sealed test was read. Nothing here changes any more.",
            "learned_until": until, "test_days": PLAN.days("test"), "recipes": recipes, "order": list(recipes), "f1_cutoffs": cutoffs,
            "parts": {p: part(p, until) for p in sorted({p for ps in recipes.values() for p in ps})},
            "hubs": {"count": len(hubs), "sha256": hub_checksum(hubs)}, "made_at_commit": dev.hm.STATE["git_commit"]}


def write(what: dict, path: Path) -> None:
    path.write_text(json.dumps(what, indent=2) + "\n", encoding="utf-8", newline="\n")


def train() -> int:
    for length in sorted({CONTROL_LENGTH, dev.choice("learning_days")}):
        dev.fit_and_score(FINAL_UNTIL, length, dev.SEEDS, [])
    return 0


def freeze() -> int:
    if FROZEN.exists():
        sys.exit(f"{FROZEN.name} exists: the freeze is made once")
    write(frozen_of(FINAL_UNTIL), FROZEN)
    print("written", FROZEN.name)
    return 0


def problems(frozen: dict) -> list[str]:
    """Everything that must be unchanged before a sealed day may be read."""
    out = changed_files(frozen)
    raw = json.loads(hl.MANIFEST.read_text(encoding="utf-8"))["files"]
    out += [f"{f.name} is missing or changed" for f in (CSV, PATTERNS) if not f.exists() or sha256(f) != raw[f.name]["sha256"]]
    if hl.git("status", "--porcelain", "--", *CODE) or not hl.git("ls-files", "docs/hi_large_frozen.json"):
        out.append("code, settings or the freeze are not committed")
    if frozen["test_days"] != PLAN.days("test") or frozen["learned_until"] != FINAL_UNTIL:
        out.append("the frozen days differ from the plan")
    sealed.check_sealed(db.connect(hl.DB, read_only=True), PLAN)
    return out


def changed_files(frozen: dict) -> list[str]:
    files = [v for p in frozen["parts"].values() for v in p["seeds"].values()]
    root = dev.MODELS.parent.parent
    out = [f"{v['file']} is missing or changed" for v in files if not (root / v["file"]).exists() or sha256(root / v["file"]) != v["sha256"]]
    if hub_checksum(large_dev.hubs_until(dev.busy(), frozen["learned_until"])) != frozen["hubs"]["sha256"]:
        out.append("the hub list changed")
    return out


# ---------------------------------------------------------------- the run

def load(place: Place, what: str, day: str, columns="*") -> pd.DataFrame:
    place.plan.check(day)
    names = columns if columns == "*" else ", ".join(columns)
    order = "t, row_id" if what == "edges" else "node_id"
    return db.connect(":memory:").execute(f"SELECT {names} FROM read_parquet('{(place.out / f'{what}_{day}.parquet').as_posix()}') ORDER BY {order}").df()


def opened(place: Place):
    """A fresh connection with the labels of the test days laid over it."""
    con = db.connect(hl.DB, read_only=True)
    sealed.tune(con, dev.OUT / "spill", memory="5GB")
    return con, opening.unseal(con, CSV, PATTERNS, place.plan)


def build(place: Place, hubs: set[int]) -> pd.DataFrame:
    """Inputs, transfers and labels of the days, each day on its own connection: one connection for all days keeps
    more memory every day and ran out on the sixth. Returns the laundering links up to the last day."""
    for day in place.plan.days("test"):
        if not (place.out / f"truth_{day}.parquet").exists():  # written last, so the day is complete
            t = time.time()
            con, n = opened(place)
            print(f"{n:,} transfers with their labels, {time.time() - t:.0f}s", flush=True)
            print(sealed.build_day(con, day, place.plan, place.out), f"{time.time() - t:.0f}s", flush=True)
            con.close()
    con, _ = opened(place)
    links = rings.laundering_links(con, PATTERNS, until=place.plan.test_end)
    con.close()
    tag(place, links, hubs)
    return links


def tag(place: Place, links: pd.DataFrame, hubs: set[int]) -> None:
    """tagged_<day>: the labels with is_hub, under_way and ring. A ring active on several of the days is one ring."""
    days = place.plan.days("test")
    of_days = links[links["day"].isin(pd.to_datetime(days))]
    nodes = np.unique(np.concatenate([load(place, "truth", d, ["node_id"])["node_id"].to_numpy() for d in days]))
    ring = pd.Series(rings.ring_ids(nodes, of_days, hubs).to_numpy(), index=nodes)
    for d in days:
        t, day = load(place, "truth", d), pd.Timestamp(d)
        old = of_days[(of_days["day"] == day) & (of_days["started"] < day)]
        if t["label"].isna().any():
            raise sealed.Sealed(f"{d} has empty labels")
        t["label"], t["is_hub"] = t["label"].astype(int), t["node_id"].isin(hubs)
        t["under_way"] = (t["label"] == 1) & t["node_id"].isin(set(old["from_node"]) | set(old["to_node"]))
        t["ring"] = ring.loc[t["node_id"]].to_numpy()
        dev.save(t, place.out / f"tagged_{d}.parquet")


def window_edges(place: Place, con, day: str) -> pd.DataFrame:
    """The transfers of the 3 days up to `day`. Days before the test come from the database, which holds no label of them."""
    parts = []
    for d in (str(x.date()) for x in pd.date_range(end=day, periods=graph.WINDOW)):
        if d in place.plan.days("test"):
            parts.append(load(place, "edges", d))
        else:
            con.execute(f"CREATE OR REPLACE TEMP VIEW part_rows AS SELECT row_id FROM transactions WHERE ts >= TIMESTAMP '{d}' AND ts < TIMESTAMP '{d}' + INTERVAL 1 DAY")
            parts.append(db.run(con, "graph_edges"))
    e = pd.concat(parts, ignore_index=True)
    e["payment_format"] = e["payment_format"].astype(str)
    return e


def score(place: Place, frozen: dict) -> None:
    import lightgbm as lgb
    import torch

    root = dev.MODELS.parent.parent
    trees_, nets = {}, {}
    for p, v in frozen["parts"].items():
        for s, m in v["seeds"].items():
            if p.startswith("gnn"):
                cfg = hg.config(int(s))
                if gnn.training_checksum(cfg) != v["training_config_sha256"][s]:
                    sys.exit("STOP: the GNN settings changed")
                net = gnn_dev.build_model(cfg)
                net.load_state_dict(gnn.load_model(root / m["file"], cfg, m["sha256"]).state_dict())
                nets.setdefault(p, {})[s] = (net.cuda().eval(), cfg)
            else:
                trees_[p, s] = lgb.Booster(model_file=str(root / m["file"]))
    con = db.connect(hl.DB, read_only=True)
    sealed.tune(con, dev.OUT / "spill", memory="2GB")
    n_nodes = int(con.execute("SELECT count(*) FROM accounts").fetchall()[0][0])
    for day in place.plan.days("test"):
        rows, t = load(place, "rows", day), time.time()
        x = rows[dev.COLUMNS].to_numpy("float64")
        for (p, s), b in trees_.items():
            keep(place, p, s, day, rows[["node_id", "day"]].assign(score=b.predict(x, raw_score=True, num_threads=8)))
        del x
        for p, by_seed in nets.items():
            g = sampling.day_graph(window_edges(place, con, day), rows[["node_id", "day", *features.FEATURES]], frozen["parts"][p]["scaling"], day,
                                   rows[["node_id", "day"]], n_nodes=n_nodes, may_be_empty=hg.NEW_BANK)
            for s, (net, cfg) in by_seed.items():
                keep(place, p, s, day, gnn_dev.score(net, g, cfg))
            del g
        print(day, f"scored in {time.time() - t:.0f}s, GPU peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)


def keep(place: Place, name: str, seed, day: str, scores: pd.DataFrame) -> None:
    dev.save(scores, place.out / f"scores_{name}-s{seed}_{day}.parquet")


def scores_of(place: Place, name: str, seed, day: str) -> pd.DataFrame:
    return load(place, f"scores_{name}-s{seed}", day)


def report(place: Place, frozen: dict, links: pd.DataFrame, hubs: set[int]) -> dict:
    """Every table together. Nothing is printed before all of it is there."""
    days, seeds = place.plan.days("test"), [str(s) for s in dev.SEEDS]
    truth = lambda d: load(place, "tagged", d)
    lists = {r: (lambda d, ps=ps: blend.average({p: [scores_of(place, p, s, d) for s in seeds] for p in ps})) for r, ps in frozen["recipes"].items()}
    rows, single, grouped = [], [], []
    con = db.connect(hl.DB, read_only=True)
    for d in days:
        t = truth(d)
        rows += [{"recipe": r, "day": d} | large_opening.day_row(t, f(d), frozen["f1_cutoffs"][r]) for r, f in lists.items()]
        single += [{"model": p, "seed": s, "day": d, "pr_auc": folds.measure(t, scores_of(place, p, s, d), draws=0)["pr_auc"]} for p in frozen["parts"] for s in seeds]
        grouped.append({"recipe": "control", "day": d} | cases.measure(lists["control"](d), t[["node_id", "label"]], links[links["day"] == pd.Timestamp(d)],
                                                                      window_edges(place, con, d), graph.day_index(pd.Timestamp(d)), folds.scaled_budget(len(t), 50), hubs))
    seen = large_dev.ranges({r: (lambda i, f=f: [f(days[i])]) for r, f in lists.items()}, lambda i: truth(days[i])[["node_id", "day", "label", "ring"]], len(days), dev.CFG["rules"]["draws"])
    order = frozen["order"]
    differences = {(b, a): large_dev.difference(seen, b, a) for i, a in enumerate(order) for b in order[i + 1:]}
    return {"runs": pd.DataFrame(rows), "seeds": pd.DataFrame(single), "cases": pd.DataFrame(grouped),
            "ranges": pd.concat([large_dev.level(seen, r).assign(recipe=r) for r in order], ignore_index=True),
            "differences": pd.concat([d.assign(pair=f"{b} minus {a}") for (b, a), d in differences.items()], ignore_index=True),
            "headline": large_opening.headline(order, differences)}


def save(place: Place, tables: dict) -> None:
    """`runs` last: once it exists the test days are closed for good."""
    place.results.mkdir(parents=True, exist_ok=True)
    write(tables["headline"], place.results / "hi_large_test_headline.json")
    for name in ("seeds", "cases", "ranges", "differences", "runs"):
        tables[name].to_csv(place.results / f"hi_large_test_{name}.csv", index=False, float_format="%.6g", lineterminator="\n")


def run(place: Place, frozen: dict) -> dict:
    hg.gpu()
    place.out.mkdir(parents=True, exist_ok=True)
    hubs = large_dev.hubs_until(dev.busy(), frozen["learned_until"])
    links = build(place, hubs)
    score(place, frozen)
    return report(place, frozen, links, hubs)


# ---------------------------------------------------------------- rehearsal and opening

def rehearse() -> int:
    """From the raw file to the tables, against what development saved for the same days and models."""
    if REHEARSAL.test_end > PLAN.sealed_from:
        raise sealed.Sealed("the rehearsal would touch sealed days")
    out = dev.OUT / "rehearsal"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*_2022-*.parquet"):  # made by an earlier rehearsal; this one has to do everything itself
        old.unlink()
    (out / "log.md").write_text("- rehearsal on development days; this is not the opening log\n", encoding="utf-8")
    place, until = Place(replace(REHEARSAL, opening_log=str(out / "log.md")), out, out), lg.until_of("3")
    frozen = frozen_of(until)
    write(frozen, out / "frozen.json")
    if changed_files(frozen):
        sys.exit("STOP: the stand-in models changed")
    tables, lines = run(place, frozen), []
    save(place, tables)
    logged = dev.runs().set_index(["model", "seed", "day"])["pr_auc"]
    measured = tables["seeds"].set_index(["model", "seed", "day"])["pr_auc"]
    for d in place.plan.days("test"):
        for what in ("rows", "edges", "truth"):
            lines.append({"check": f"{what} {d}", "same": load(place, what, d).equals(dev.read(what, d)), "largest_difference": ""})
        a, b = load(place, "tagged", d), dev.tagged(d)
        tags = ["node_id", "label", "is_hub", "under_way", "listed"]
        same_rings = a.groupby("ring")["node_id"].min().sort_values().tolist() == b.groupby("ring")["node_id"].min().sort_values().tolist()
        lines.append({"check": f"labels, tags and rings {d}", "same": a[tags].equals(b[tags]) and same_rings, "largest_difference": ""})
        for p in frozen["parts"]:
            for s in dev.SEEDS:
                gap = score_gap(scores_of(place, p, s, d), dev.load(dev.score_path(f"{p}-{until}", s, d)), d)
                got, want = measured[p, str(s), d], logged[f"{p}-{until}", s, d]
                lines.append({"check": f"{p} seed {s} {d}: PR-AUC {got:.6f}, logged {want:.6f}", "same": gap == 0 and abs(got - want) <= 1e-5, "largest_difference": gap})
    table = pd.DataFrame(lines)
    table.to_csv(dev.RES / "hi_large_rehearsal.csv", index=False, lineterminator="\n")
    ok = bool(table["same"].all())
    print(table.to_string(index=False))
    print("REHEARSAL: " + ("everything is the same" if ok else "DIFFERENT"))
    return int(not ok)


def open_test(frozen: dict, words: str, again: str | None) -> int:
    log, done = Path(PLAN.opening_log), Path(PLAN.result)
    if len(words.strip()) < 10:
        sys.exit("--yes needs Zayyan's own words")
    if done.exists():
        sys.exit("the test days were already scored: there is no second opening")
    if log.exists() != bool(again):
        sys.exit("the opening is already logged. If it crashed before any score was shown, give the reason with --again" if log.exists()
                 else "--again is only for a run that was already logged")
    if again:
        first = next(line for line in log.read_text(encoding="utf-8").splitlines() if line.startswith("- ")).split("commit ")[1].split()[0]
        if hl.git("diff", "--name-only", first, "--", *CODE):
            sys.exit(f"the code changed since the logged run ({first}): only the same code may run again")
    text = log.read_text(encoding="utf-8") if log.exists() else "# Openings of HI-Large test A (Sep 26 - Oct 16)\n\n"
    text += f"- {datetime.now():%Y-%m-%d %H:%M} | commit {hl.git('rev-parse', '--short', 'HEAD')} | {'again, ' + again if again else 'opened'} | Zayyan: {words.strip()}\n"
    log.write_text(text, encoding="utf-8", newline="\n")
    place = Place(PLAN, dev.OUT / "test", dev.RES)
    tables = run(place, frozen)
    save(place, tables)
    top = tables["seeds"]["pr_auc"].max()
    if top > dev.CFG["rules"]["leak_pr_auc"]:
        print(f"STOP LINE: a PR-AUC of {top:.3f} is a finding to explain, not a result")
    print(tables["ranges"].round(4).to_string(index=False), tables["differences"].round(4).to_string(index=False), tables["headline"], sep="\n")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("train", "freeze", "check", "rehearse", "open"))
    p.add_argument("--yes", default="")
    p.add_argument("--again")
    a = p.parse_args()
    stay_awake()
    if a.what in ("train", "freeze", "rehearse"):
        return {"train": train, "freeze": freeze, "rehearse": rehearse}[a.what]()
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    found = problems(frozen)
    print("\n".join(f"PROBLEM: {x}" for x in found) or "everything is frozen and unchanged", flush=True)
    if a.what == "check" or found:
        return int(bool(found))
    return open_test(frozen, a.yes, a.again)


if __name__ == "__main__":
    sys.exit(main())
