"""Export saved results for the demo screen. Sep 7-8 only, made-up names, no label, no node id.

  python scripts/export_demo.py local  [--k 25]   exact totals -> data/demo/demo.json (not in git)
  python scripts/export_demo.py public [--k 25]   banded totals; refused unless every case looks like at least 10 accounts
  python scripts/export_demo.py site               real totals and invented accounts -> data/demo/site.json, the only form for a public demo
  python scripts/export_demo.py results            model comparison and checks -> data/demo/results.json (totals only)
Reads only the first K accounts' features and the transfers of Sep 5-8, so it needs little memory. The full checks of the
saved files are the service's (service.load_store); here the score store's checksum is checked.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import lightgbm as lgb  # noqa: E402
import pandas as pd  # noqa: E402

from mulewatch import db, demo, graph, score_store as ss, service as sv  # noqa: E402

OUT = ROOT / "data" / "demo"


def light_store(root: Path, k: int) -> sv.Store:
    manifest = json.loads((root / "docs" / "tree_v2_manifest.json").read_text(encoding="utf-8"))
    scores = ss.load(root / ss.STORE_FILE, root / "docs" / "score_store_manifest.json")
    scores = scores[scores["sample"] == "validation"].reset_index(drop=True)
    place = scores.groupby("day")["score_gnn"].rank(method="min", ascending=False)
    wanted = scores.loc[place <= k, ["node_id", "day"]]
    con = db.open_parquet({"f": root / "data" / "features" / "validation.parquet", "a": root / "data" / "graph" / "edges_train.parquet",
                           "b": root / "data" / "graph" / "edges_validation.parquet"})
    con.execute("SET memory_limit = '1GB'; SET threads = 2")
    con.register("wanted", wanted)
    feats = con.execute("SELECT f.* FROM f JOIN wanted w ON f.node_id = w.node_id AND f.day = w.day").df()
    feats["day"] = feats["day"].astype(scores["day"].dtype)
    first = graph.day_index(pd.Timestamp(demo.DAYS[0]) - pd.Timedelta(days=graph.WINDOW - 1)) * graph.DAY_MINUTES
    cols = ", ".join(graph.EDGE_COLUMNS)
    edges = con.execute(f"SELECT {cols} FROM a WHERE t >= {first} UNION ALL SELECT {cols} FROM b").df()
    return sv.Store(scores=scores, features=feats.set_index(["day", "node_id"], drop=False).sort_index(), edges=edges,
                    booster=lgb.Booster(model_file=str(root / manifest["model_file"].split(" ")[0])), columns=manifest["columns"], info={})


def write(name: str, content: dict) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    path.write_text(json.dumps(content, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("written", path.relative_to(ROOT).as_posix(), f"{path.stat().st_size / 1024:.0f} KB")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("form", choices=("local", "public", "results", "site"))
    p.add_argument("--k", type=int, default=25)
    a = p.parse_args()
    if a.form == "site":
        return write("site.json", demo.site(ROOT))
    if a.form == "results":
        return write("results.json", demo.results(ROOT))
    store = light_store(ROOT, a.k)
    if a.form == "public":
        worst = []
        for d in demo.DAYS:
            nodes = [x["node_id"] for x in store.alerts(pd.Timestamp(d), a.k)["alerts"]]
            t = demo.linkage(store.edges, nodes, pd.Timestamp(d))
            print(d, f"{len(t)} cases; look like fewer than {demo.ALIKE} accounts: by totals {(t['alike_totals'] < demo.ALIKE).sum()}, "
                  f"with the flow picture {(t['alike_flow'] < demo.ALIKE).sum()}; one of a kind with the picture {(t['alike_flow'] == 1).sum()}")
            worst.append(t["alike_flow"].min())
        if min(worst) < demo.ALIKE:
            print("NOT EXPORTED: a case could be linked back to its account")
            return 1
    return write("demo.json" if a.form == "local" else "demo_public.json", demo.export(store, a.k, exact=a.form == "local"))


if __name__ == "__main__":
    sys.exit(main())
