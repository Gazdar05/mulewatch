"""Files for the local service on release 2 (src/mulewatch/release2_store.py): scores of the frozen models on Sep 3-8. Needs the GPU, reads no label.

  python scripts/build_service_r2.py

Release 2 learned from these days, so the scores are in-sample: they show how the tool works and are never a result.
Before anything is written, both models score Sep 9 again and must give the saved set-up scores exactly.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import hi_medium_gnn as hg  # noqa: E402
import hi_medium_trees as hm  # noqa: E402
from hi_medium_freeze import saved_scores  # noqa: E402
from mulewatch import db, gnn, gnn_dev, release2_store as r2, sampling, service as sv  # noqa: E402

SEED, CHECK = "0", "2022-09-09"


def write(frame: pd.DataFrame, rel: str) -> None:
    path = hm.ROOT / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    db.connect(":memory:").from_df(frame).write_parquet(str(path))


def main() -> int:
    import torch

    frozen = json.loads((hm.ROOT / "docs" / "hi_medium_frozen.json").read_text(encoding="utf-8"))["recipes"]
    models = {m: {k: frozen[m]["seeds"][SEED][k] for k in ("file", "sha256")} for m in sv.RELEASE_2.models}
    tree_file = hm.ROOT / models["partner"]["file"]
    if r2.sha256(tree_file) != models["partner"]["sha256"]:
        sys.exit("STOP: the partner tree is not the frozen one")
    booster, columns = lgb.Booster(model_file=str(tree_file)), hm.COLUMNS["partner"]
    hg.gpu()
    cfg = hg.config(int(SEED))
    net = gnn_dev.build_model(cfg)
    net.load_state_dict(gnn.load_model(hm.ROOT / models["gnn"]["file"], cfg, models["gnn"]["sha256"]).state_dict())
    net = net.to("cuda").eval()

    def scores(disk, i: int, day: str) -> pd.DataFrame:
        rows, g = hm.read("rows", day, ["node_id", *columns]), disk[i]
        # every active account is scored, also the hubs the models did not learn from; no label goes in
        every = sampling.DayGraph(g.data, torch.from_numpy(rows["node_id"].to_numpy(copy=True)), None, g.day, g.window)
        gnn_scores = gnn_dev.score(net, every, cfg)
        if not np.array_equal(gnn_scores["node_id"], rows["node_id"]):
            sys.exit(f"STOP: {day}: the two models score different accounts")
        return pd.DataFrame({"node_id": rows["node_id"], "score_partner": booster.predict(rows[columns].to_numpy("float64"), raw_score=True), "score_gnn": gnn_scores["score"]})

    setup, learn = gnn_dev.DiskGraphs(hg.GRAPHS, hg.SETUP), gnn_dev.DiskGraphs(hg.GRAPHS, hg.LEARN)
    again, same = scores(setup, 0, CHECK), {}
    setup.let_go()
    for m in sv.RELEASE_2.models:
        saved = saved_scores(m, frozen[m]["length"], int(SEED), CHECK).sort_values("node_id")["score"].to_numpy()
        same[m] = bool(np.array_equal(saved, again[f"score_{m}"]))
    print(CHECK, "same as the saved scores:", same, flush=True)
    if not all(same.values()):
        sys.exit("STOP: a model does not give its saved scores")
    con = db.connect(hm.ROOT / "data" / "hi_medium.duckdb", read_only=True)
    for day in r2.EDGE_DAYS:
        if day not in sv.SERVED_DAYS:
            e = hg.day_edges(con, day)
            write(e.assign(payment_format=e["payment_format"].astype(str)), r2.edges_file(day))
    con.close()
    for i, day in enumerate(sv.SERVED_DAYS):
        s = scores(learn, i, day)
        write(s, r2.scores_file(day))
        print(day, f"{len(s):,} accounts", flush=True)
    (hm.ROOT / r2.MANIFEST).write_text(json.dumps({
        "toy": False, "note": "Release 2 models, seed 0, on days they learned from: in-sample, never a result. Files stay on the laptop.",
        "same_as_saved_on_Sep_9": same, "columns": columns, "models": models, "files": {f: r2.sha256(hm.ROOT / f) for f in r2.files()}}, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("written", r2.MANIFEST)
    return 0


if __name__ == "__main__":
    sys.exit(main())
