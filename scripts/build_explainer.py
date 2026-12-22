"""Collect every number the explainer page shows, each with its source, into docs/explainer/data.js.

Reads only committed files under docs/ (results tables, manifests, logs, TASKS). It never opens the
database, the raw data, the features or a model, and writes only totals.

Every fact is {"v": value, "src": "<file>: <row or key>"}. A fact computed from others says so in its
source ("computed: a / b, from ..."). The page (docs/explainer/index.html + app.js) shows values only
from here and shows the source on hover.

Run:            .venv/Scripts/python -I scripts/build_explainer.py
Check only:     .venv/Scripts/python -I scripts/build_explainer.py --check
"""

import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
RES = DOCS / "results"
OUT = DOCS / "explainer" / "data.js"
TREE = "tree 15/200 (all 40)"


def _rel(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(path).name


def _plain(x):
    """numpy and pandas scalars to plain JSON values; NaN to None."""
    if hasattr(x, "item"):
        x = x.item()
    if isinstance(x, float) and x != x:
        return None
    return x


def from_csv(path, column: str, /, **where) -> dict:
    """The value in `column` of the one row matching `where`. Zero or several rows is an error."""
    t = pd.read_csv(path)
    mask = pd.Series(True, index=t.index)
    for k, v in where.items():
        mask &= t[k] == v
    if mask.sum() != 1:
        raise ValueError(f"{_rel(path)}: {mask.sum()} rows match {where}, need exactly 1")
    cond = ", ".join(f"{k}={v!r}" for k, v in where.items())
    return {"v": _plain(t.loc[mask, column].iloc[0]), "src": f"{_rel(path)}: row {cond}, column {column}"}


def from_json(path, dotted: str) -> dict:
    node = json.loads(Path(path).read_text(encoding="utf-8"))
    for part in dotted.split("."):
        node = node[part]
    return {"v": _plain(node), "src": f"{_rel(path)}: {dotted}"}


def from_text(path, pattern: str, what: str, group: int = 1) -> dict:
    """A number written in a document, found by a pattern; commas removed."""
    text = Path(path).read_text(encoding="utf-8")
    hits = re.findall(pattern, text)
    if len(hits) != 1:
        raise ValueError(f"{_rel(path)}: pattern for {what} matched {len(hits)} times, need 1")
    raw = hits[0] if isinstance(hits[0], str) else hits[0][group - 1]
    raw = raw.replace(",", "")
    return {"v": float(raw) if "." in raw else int(raw), "src": f"{_rel(path)}: {what}"}


def computed(value, how: str, *facts) -> dict:
    files = sorted({p for f in facts for p in re.findall(r"docs/[\w./-]+\.(?:csv|json|md)", f["src"])})
    return {"v": _plain(value), "src": f"computed: {how}, from {', '.join(files)}"}


def table(path, columns, query=None, sort=None, ascending=False, head=None) -> dict:
    t = pd.read_csv(path)
    if query is not None:
        t = t.query(query)
    if sort is not None:
        t = t.sort_values(sort, ascending=ascending, kind="stable")
    if head is not None:
        t = t.head(head)
    rows = [{c: _plain(v) for c, v in zip(columns, r)} for r in t[columns].itertuples(index=False)]
    how = "; ".join(x for x in (f"where {query}" if query else "", f"top {head} by {sort}" if head else "") if x)
    src = _rel(path) + (f" ({how})" if how else "")
    return {"src": src, "rows": rows}


# ---------------------------------------------------------------------------------------------------

def _facts() -> dict:
    f = {}
    split = DOCS / "split_manifest.json"
    for part in ("train", "validation", "test", "stress"):
        for key in ("first_day", "last_day", "n_days", "transfers", "laundering_transfers",
                    "active_account_days", "positive_account_days", "positive_accounts", "hub_account_days",
                    "continuing_positive_account_days"):
            f[f"split.{part}.{key}"] = from_json(split, f"parts.{part}.{key}")
    pos, act = f["split.validation.positive_account_days"], f["split.validation.active_account_days"]
    f["val.base_rate"] = computed(pos["v"] / act["v"], "validation positive account-days / active account-days", pos, act)
    f["val.negatives"] = computed(act["v"] - pos["v"], "active minus positive account-days", pos, act)
    f["val.accuracy_say_no"] = computed(1 - pos["v"] / act["v"], "accuracy of always answering 'not a mule'", pos, act)
    f["val.one_in"] = computed(round(act["v"] / pos["v"]), "active / positive account-days, rounded", pos, act)
    hd, nd = f["split.train.hub_account_days"], f["split.train.n_days"]
    f["hubs.count"] = computed(hd["v"] // nd["v"], "train hub account-days / train days (a hub is active every day)", hd, nd)
    all_t = [f[f"split.{p}.transfers"] for p in ("train", "validation", "test", "stress")]
    f["split.all.transfers"] = computed(sum(x["v"] for x in all_t), "sum of the four parts' transfers", *all_t)

    model = DOCS / "model_manifest.json"
    for key in ("num_leaves", "min_leaf", "rounds", "class_weight", "learning_rows", "learning_positives", "f1_cutoff"):
        f[f"model.{key}"] = from_json(model, key)
    f["model.columns"] = computed(len(from_json(model, "columns")["v"]), "number of model columns", from_json(model, "columns"))
    feat = DOCS / "feature_manifest.json"
    f["features.count"] = computed(len(from_json(feat, "features")["v"]), "number of approved columns", from_json(feat, "features"))
    f["features.first_learn_day"] = from_json(feat, "first_learn_day")

    met = DOCS / "metrics_definition.md"
    f["bar.all"] = from_text(met, r"PR-AUC (0\.\d+) overall \*\*and\*\* 0\.\d+ without hubs",
                             "'The bar for a model', overall")
    f["bar.no_hubs"] = from_text(met, r"PR-AUC 0\.\d+ overall \*\*and\*\* (0\.\d+) without hubs",
                                 "'The bar for a model', without hubs")

    res = RES / "results.csv"
    full = ("pr_auc", "pr_auc_low", "pr_auc_high", "positives", "f1", "flagged_at_cutoff",
            "precision_100", "recall_100", "ceiling_100", "hits_100")
    per_day = ("pr_auc", "positives", "f1", "precision_100", "recall_100", "ceiling_100", "hits_100")
    tags_only = ("positives", "hits_100", "recall_100")  # listed/unlisted tag positives only: no PR-AUC
    for view, tag, cols in (("all", "all", full), ("no hubs", "no_hubs", full), ("new accounts", "new", full),
                            ("2022-09-07", "sep7", per_day), ("2022-09-08", "sep8", per_day),
                            ("listed", "listed", tags_only), ("unlisted", "unlisted", tags_only)):
        for col in cols:
            f[f"tree.{col}.{tag}"] = from_csv(res, col, run=TREE, view=view)
    t, b = f["tree.pr_auc.all"], f["bar.all"]
    f["tree.times_bar"] = computed(t["v"] / b["v"], "tree PR-AUC / bar (overall)", t, b)
    f["tree.times_base"] = computed(t["v"] / f["val.base_rate"]["v"], "tree PR-AUC / validation base rate",
                                    t, f["val.base_rate"])
    f["tree.share_of_ceiling_100"] = computed(f["tree.recall_100.all"]["v"] / f["tree.ceiling_100.all"]["v"],
                                              "recall at 100 a day / ceiling at 100 a day",
                                              f["tree.recall_100.all"], f["tree.ceiling_100.all"])
    for run, tag in (("counterparties today", "counterparties"), ("ACH count", "ach_count"), ("random", "random")):
        f[f"floor.{tag}.all"] = from_csv(res, "pr_auc", run=run, view="all")
        f[f"floor.{tag}.no_hubs"] = from_csv(res, "pr_auc", run=run, view="no hubs")
        f[f"floor.{tag}.high.all"] = from_csv(res, "pr_auc_high", run=run, view="all")
    for abl, tag in (("B without Day 8", "B"), ("D Day 6 only", "D"), ("G without ACH columns", "G"),
                     ("A all 40", "A"), ("E without Day 7", "E")):
        for col in ("validation_pr_auc", "holdout_pr_auc_all", "columns", "validation_pr_auc_low",
                    "validation_pr_auc_high"):
            f[f"abl.{tag}.{col}"] = from_csv(RES / "ablations.csv", col, ablation=abl)

    chk = RES / "day10_checks.csv"
    shuffled = pd.read_csv(chk).query("check.str.startswith('11 shuffled')", engine="python")
    f["check.shuffled.seeds"] = {"v": int(len(shuffled)), "src": f"{_rel(chk)}: rows '11 shuffled labels, seed 1-5'"}
    f["check.shuffled.max_times_base"] = {"v": float(shuffled.times_base.max()),
                                          "src": f"{_rel(chk)}: rows '11 shuffled labels', largest times_base"}
    f["check.shuffled.min_times_base"] = {"v": float(shuffled.times_base.min()),
                                          "src": f"{_rel(chk)}: rows '11 shuffled labels', smallest times_base"}
    f["check.holdout.base_rate"] = from_csv(chk, "base_rate", check="11 shuffled labels, seed 1")
    f["check.holdout.rows"] = from_csv(chk, "rows", check="11 shuffled labels, seed 1")
    f["check.lookup.pr_auc"] = from_csv(chk, "pr_auc_all", check="13a exact lookup (no model)")
    f["check.depth3.pr_auc"] = from_csv(chk, "pr_auc_all", check="13b depth-3 tree")
    f["check.holdout.all40"] = from_csv(chk, "pr_auc_all", check="7a calendar Sep 03+04+05 -> 06, all 40")
    f["check.holdout.day6"] = from_csv(chk, "pr_auc_all", check="7a calendar Sep 03+04+05 -> 06, Day 6 only")

    imp = RES / "importance.csv"
    f["imp.ach.gain"] = from_csv(imp, "gain_share", column="max_usd_ach")
    f["imp.ach.contrib_val"] = from_csv(imp, "contrib_share_validation", column="max_usd_ach")
    pat = RES / "pattern_breakdown.csv"
    f["pattern.unlisted.positives"] = from_csv(pat, "positives", typology="UNLISTED", view="all")
    f["pattern.unlisted.share_100"] = from_csv(pat, "share_100", typology="UNLISTED", view="all")
    f["pattern.unlisted.share_1000"] = from_csv(pat, "share_1000", typology="UNLISTED", view="all")
    f["pattern.unlisted.share_5000"] = from_csv(pat, "share_5000", typology="UNLISTED", view="all")
    fmt = RES / "format_breakdown.csv"
    f["format.ach.positives"] = from_csv(fmt, "positives", payment_format="ACH", view="all")
    share = computed(f["format.ach.positives"]["v"] / pos["v"], "positive account-days with an ACH laundering transfer (a day can carry several formats) / validation positives",
                     f["format.ach.positives"], pos)
    f["format.ach.share_of_positives"] = share
    fs = RES / "feature_scores.csv"
    v = pd.read_csv(fs).query("view == 'all' and split == 'validation Sep 7-8'")
    top = v.sort_values("high_first", ascending=False, kind="stable").iloc[0]
    where = "view='all', split='validation Sep 7-8'"
    f["single.best"] = {"v": float(top.high_first), "src": f"{_rel(fs)}: largest high_first where {where} (row feature={top.feature!r})"}
    f["single.best_name"] = {"v": str(top.feature), "src": f"{_rel(fs)}: feature with the largest high_first where {where}"}
    f["single.best_times_base"] = computed(top.high_first / top.base_rate, "best single column PR-AUC / its base rate",
                                           f["single.best"])
    tl = RES / "tuning_log.csv"
    f["tuning.tries"] = {"v": int(len(pd.read_csv(tl))), "src": f"{_rel(tl)}: number of rows"}

    g = DOCS / "graph_manifest.json"
    f["graph.nodes"] = from_json(g, "node_count")
    f["graph.window_days"] = from_json(g, "window_days")
    f["graph.edge_inputs"] = computed(len(from_json(g, "edge_features")["v"]), "number of edge inputs",
                                      from_json(g, "edge_features"))
    f["graph.node_inputs"] = computed(len(from_json(g, "node_inputs")["v"]), "number of node inputs",
                                      from_json(g, "node_inputs"))
    f["graph.seeds"] = from_json(g, "seeds.rows")
    f["graph.seed_positives"] = from_json(g, "seeds.positives")
    f["graph.all_checks_pass"] = from_json(g, "all_checks_pass")
    for day in ("2022-09-03", "2022-09-04", "2022-09-05", "2022-09-06", "2022-09-07", "2022-09-08"):
        f[f"graph.window_edges.{day}"] = from_json(g, f"real_checks.{day}.edges")
    f["graph.train_edges"] = from_json(g, "parts.train.edges")

    mem = RES / "gnn_memory_real.csv"
    f["mem.main.amp"] = from_csv(mem, "peak_mib", setting="real-full-09-03-w3-h64-l2-amp")
    f["mem.main.fp32"] = from_csv(mem, "peak_mib", setting="real-full-09-03-w3-h64-l2-fp32")
    f["mem.sampled.amp"] = from_csv(mem, "peak_mib", setting="real-sampled-09-03-w3-h64-l2-amp-f25x25")
    f["mem.oom"] = {"v": int((pd.read_csv(mem).status == "oom").sum()), "src": f"{_rel(mem)}: rows with status 'oom'"}
    gm = DOCS / "gnn_memory.md"
    f["mem.gpu_total"] = from_text(gm, r"The GPU has ([\d,]+) MiB", "'Real fit': the GPU size")
    f["mem.fit_line"] = from_text(gm, r"Rows with a peak above about ([\d,]+) MiB", "'Real fit': the fit line")

    sc = RES / "sampling_checks.csv"

    def samp(section, day, name, cast=int):
        d = from_csv(sc, "value", section=section, day=day, name=name)
        d["v"] = cast(d["v"])
        return d

    bud = from_json(DOCS / "gnn_neighbour_budget.json", "neighbour_budget.per_direction_per_step")
    f["samp.budget"] = computed(bud["v"][0], "neighbour budget per direction per step (first of the two steps)", bud)
    f["samp.hub.busiest"] = samp("hub_numbers", "2022-09-03", "busiest_hub_degree")
    f["samp.hub.transfers"] = samp("coverage", "2022-09-03", "hub_hears_from_payees_k25_transfers")
    f["samp.hub.kept"] = samp("coverage", "2022-09-03", "hub_hears_from_payees_k25_transfers_kept")
    for k in (5, 10, 15, 25):
        for direction, key in (("hears_from_payers", "payers"), ("hears_from_payees", "payees")):
            a = samp("coverage", "2022-09-03", f"non_hub_{direction}_k{k}_accounts_complete")
            b = samp("coverage", "2022-09-03", f"non_hub_{direction}_k{k}_accounts")
            f[f"samp.cov.{key}.k{k}"] = computed(a["v"] / b["v"], "share of non-hub accounts that hear from ALL their "
                                                 "transfers in that direction (scored day Sep 3)", a, b)
    f["samp.mem.full_amp"] = samp("gpu", "2022-09-03", "full_all_amp_peak_mib", float)
    f["samp.mem.full_fp32"] = samp("gpu", "2022-09-03", "full_all_fp32_peak_mib", float)
    f["samp.mem.sampled"] = samp("gpu", "2022-09-03", "sampled_25x25_amp_peak_mib", float)
    f["samp.time.full"] = samp("gpu", "2022-09-03", "full_all_amp_seconds_per_pass", float)
    f["samp.time.sampled"] = samp("gpu", "2022-09-03", "sampled_25x25_amp_seconds_per_pass", float)
    f["samp.steps.sampled"] = samp("gpu", "2022-09-03", "sampled_25x25_amp_steps_per_pass")
    f["samp.hub.weekend_partners"] = samp("hub_partners_by_day", "2022-09-03", "partners (Saturday)")
    f["samp.hub.weekday_partners"] = samp("hub_partners_by_day", "2022-09-05", "partners (Monday)")
    rc = pd.read_csv(sc)
    rc = rc[rc.section == "real_checks"]
    f["samp.checks.total"] = {"v": int(len(rc)), "src": f"{_rel(sc)}: rows in section 'real_checks'"}
    f["samp.checks.passed"] = {"v": int((rc.value.astype(str) == "True").sum()),
                               "src": f"{_rel(sc)}: 'real_checks' rows equal to True"}

    gr = RES / "gnn_runs.csv"
    full_id, samp_id = "path-full-h64-l2-sum-lr0.001-s0", "path-sampled-h64-l2-sum-lr0.001-s0"
    f["gnn.path.full.pr"] = from_csv(gr, "pr_auc", run_id=full_id)
    f["gnn.path.samp.pr"] = from_csv(gr, "pr_auc", run_id=samp_id)
    f["gnn.path.samp.low"] = from_csv(gr, "pr_auc_low", run_id=samp_id)
    f["gnn.path.full.maxscore"] = from_csv(gr, "max_abs_score", run_id=full_id)
    f["gnn.base"] = from_csv(gr, "base_rate", run_id=samp_id)
    f["gnn.shuf.line"] = computed(2 * f["gnn.base"]["v"], "twice the Sep 6 base rate (the stop line agreed in advance)", f["gnn.base"])
    f["gnn.shuf.first"] = from_csv(gr, "pr_auc", run_id="shuffled-sampled-h64-l2-sum-lr0.001-s0")
    fixed = [from_csv(gr, "pr_auc", run_id=f"shuffled-fixed-sampled-h64-l2-sum-lr0.001-s{i}") for i in range(3)]
    f["gnn.shuf.fixed.max"] = computed(max(x["v"] for x in fixed), "highest of the three fixed-epoch shuffled runs", *fixed)
    f["gnn.shuf.fixed.min"] = computed(min(x["v"] for x in fixed), "lowest of the three fixed-epoch shuffled runs", *fixed)
    un = [from_csv(gr, "pr_auc", run_id=f"untrained-sampled-h64-l2-sum-lr0.001-s{i}") for i in range(10)]
    f["gnn.untrained.max"] = computed(max(x["v"] for x in un), "highest of ten untrained networks", *un)
    f["gnn.untrained.min"] = computed(min(x["v"] for x in un), "lowest of ten untrained networks", *un)
    seeds = [from_csv(gr, "pr_auc", run_id=f"seeds-sampled-h64-l2-sum-lr0.001-s{i}") for i in range(3)]
    f["gnn.seed.spread"] = computed(max(x["v"] for x in seeds) - min(x["v"] for x in seeds),
                                    "highest minus lowest of the three seed runs", *seeds)
    grid = pd.read_csv(gr).query("kind == 'grid'")
    f["gnn.grid.n"] = {"v": int(len(grid)), "src": f"{_rel(gr)}: rows with kind 'grid'"}
    f["gnn.grid.stable"] = {"v": int(grid.stable.sum()), "src": f"{_rel(gr)}: grid rows with stable True"}
    f["gnn.grid.best"] = {"v": _plain(grid.pr_auc.max()), "src": f"{_rel(gr)}: highest pr_auc among grid rows"}
    f["gnn.grid.worst"] = {"v": _plain(grid.pr_auc.min()), "src": f"{_rel(gr)}: lowest pr_auc among grid rows"}
    f["gnn.grid.peak"] = {"v": _plain(grid.peak_mib.max()), "src": f"{_rel(gr)}: highest peak_mib among grid rows"}
    f["gnn.tree.pr"] = from_csv(RES / "holdout.csv", "pr_auc_all", num_leaves=15, min_leaf=200)

    man = DOCS / "gnn_manifest.json"
    gnn_run = from_json(man, "run_name")["v"]
    for view, tag, cols in (("all", "all", ("pr_auc", "pr_auc_low", "pr_auc_high", "f1", "precision_100", "recall_100",
                                            "hits_100")),
                            ("no hubs", "no_hubs", ("pr_auc",)), ("new accounts", "new", ("pr_auc",)),
                            ("unlisted", "unlisted", ("positives", "hits_100"))):
        for col in cols:
            f[f"gnnv.{col}.{tag}"] = from_csv(res, col, run=gnn_run, view=view)
    f["gnnv.f1_cutoff"] = from_json(man, "f1_cutoff")
    f["gnnv.identical"] = from_json(man, "two_fits.identical_scores")
    f["gnnv.agree.diff"] = from_json(man, "two_fits.agree_line.max_pr_auc_diff")
    f["gnnv.agree.shared"] = from_json(man, "two_fits.agree_line.min_shared_top100")
    gt = RES / "gnn_tuning_log.csv"
    tries = pd.read_csv(gt)
    top, picked = tries.loc[tries.pr_auc.idxmax()], from_json(man, "setting.name")["v"]
    f["gnnv.tries"] = {"v": int(len(tries)), "src": f"{_rel(gt)}: number of rows"}
    f["gnnv.best"] = {"v": _plain(top.pr_auc), "src": f"{_rel(gt)}: highest pr_auc"}
    f["gnnv.best_low"] = {"v": _plain(top.pr_auc_low), "src": f"{_rel(gt)}: pr_auc_low of the try with the highest pr_auc"}
    f["gnnv.worst"] = {"v": _plain(tries.pr_auc.min()), "src": f"{_rel(gt)}: lowest pr_auc"}
    f["gnnv.seconds"] = from_csv(gt, "seconds", **{"try": picked})
    f["gnnv.best_seconds"] = from_csv(gt, "seconds", **{"try": top["try"]})
    gp, gb = RES / "gnn_pattern_breakdown.csv", RES / "gnn_budget_curve.csv"
    f["gnnv.unlisted.share_1000"] = from_csv(gp, "share_1000", typology="UNLISTED", view="all")
    f["gnnv.precision_500"] = from_csv(gb, "precision", k=500, view="all")
    f["gnnv.tree.precision_500"] = from_csv(RES / "budget_curve.csv", "precision", k=500, view="all")
    other = pd.read_csv(RES / "gnn_format_breakdown.csv").query("view == 'all' and payment_format != 'ACH'")
    f["gnnv.nonach.found_1000"] = {"v": _plain(other.found_1000.sum()),
                                   "src": f"{_rel(RES / 'gnn_format_breakdown.csv')}: sum of found_1000, formats other than ACH, view 'all'"}
    f["gnnv.nonach.positives"] = {"v": int(other.positives.sum()),
                                  "src": f"{_rel(RES / 'gnn_format_breakdown.csv')}: sum of positives, formats other than ACH, view 'all'"}

    ab = RES / "gnn_ablations.csv"
    for name, key in (("base", "base"), ("no graph", "nograph"), ("no tree columns", "notree"),
                      ("hears from payees only", "payees"), ("hears from payers only", "payers"),
                      ("growing graph", "growing"), ("shuffled labels, seed 0", "shuf0")):
        f[f"abg.{key}"] = from_csv(ab, "pr_auc", kind=name)
    seeds = [from_csv(ab, "pr_auc", kind=k) for k in ("base", "base seed 1", "base seed 2")]
    f["abg.spread"] = computed(max(x["v"] for x in seeds) - min(x["v"] for x in seeds),
                               "highest minus lowest of the three base seeds", *seeds)
    diag = RES / "gnn_shuffle_diagnosis.csv"
    d = pd.read_csv(diag)
    for kind in ("shuffled", "untrained"):
        v = d[d.kind == kind].pr_auc
        f[f"diag.{kind}.mean"] = {"v": _plain(v.mean()), "src": f"{_rel(diag)}: mean pr_auc, rows with kind '{kind}'"}
        f[f"diag.{kind}.over"] = {"v": int((v > 2 * f["gnn.base"]["v"]).sum()),
                                  "src": f"{_rel(diag)}: rows with kind '{kind}' above twice the base rate"}

    prof = RES / "gnn_profile.csv"
    for path in ("sampled", "full"):
        f[f"prof.{path}.epoch"] = from_csv(prof, "epoch_seconds", path=path, what="train")
        f[f"prof.{path}.train_mib"] = from_csv(prof, "peak_mib", path=path, what="train")
        f[f"prof.{path}.score"] = from_csv(prof, "score_seconds", path=path, what="score", day="2022-09-06")

    v2_run = from_json(DOCS / "tree_v2_manifest.json", "run_name")["v"]
    for view, tag, cols in (("all", "all", ("pr_auc", "pr_auc_low", "pr_auc_high", "precision_100")), ("new accounts", "new", ("pr_auc",))):
        for col in cols:
            f[f"v2.{col}.{tag}"] = from_csv(res, col, run=v2_run, view=view)
    v2t = pd.read_csv(RES / "tree_v2_tuning_log.csv")
    f["v2.collapsed"] = {"v": int((v2t.pr_auc < 0.01).sum()), "src": f"{_rel(RES / 'tree_v2_tuning_log.csv')}: tries with pr_auc below 0.01"}
    f["v2.tries"] = {"v": int(len(v2t)), "src": f"{_rel(RES / 'tree_v2_tuning_log.csv')}: number of rows"}

    plan = DOCS / "model_plan_v2.json"
    f["plan.tries.gnn"] = from_json(plan, "validation_try_budget.gnn")
    f["plan.tries.tree_v2"] = from_json(plan, "validation_try_budget.tree_v2")

    vlog = (DOCS / "validation_use_log.md").read_text(encoding="utf-8")
    vlog = vlog[:vlog.index("\n| 38 |")]  # the page is frozen as release 1, which ends at row 37
    f["log.validation_reads"] = {"v": len(re.findall(r"^\| \d+ \|", vlog, flags=re.M)),
                                 "src": "docs/validation_use_log.md: numbered table rows"}
    ulog = (DOCS / "test_unlock_log.md").read_text(encoding="utf-8")
    for part in ("test", "stress"):
        f[f"log.{part}_unlocks"] = {"v": len(re.findall(rf"^- [^|]*\| {part} \|", ulog, flags=re.M)),
                                    "src": f"docs/test_unlock_log.md: '- ' lines whose part is {part}"}

    # Day 18: the one opening of the test and stress days
    ct, cs, cp = RES / "compare_test.csv", RES / "compare_stress.csv", RES / "compare_test_paired.csv"
    for key, model in (("gnn", "GNN"), ("v1", "tree v1"), ("v2", "tree v2")):
        for col in ("pr_auc", "pr_auc_low", "pr_auc_high", "f1", "precision_100"):
            f[f"test.{key}.{col}"] = from_csv(ct, col, model=model, view="all")
        f[f"test.{key}.pr_auc.sep9"] = from_csv(ct, "pr_auc", model=model, view="2022-09-09")
        f[f"test.{key}.pr_auc.sep10"] = from_csv(ct, "pr_auc", model=model, view="2022-09-10")
        f[f"stress.{key}.share"] = from_csv(cs, "share_flagged_at_frozen_cutoff", model=model)
    for col in ("difference", "low", "high"):
        f[f"test.gnn_v2.{col}"] = from_csv(cp, col, a="GNN", b="tree v2", view="all")
    f["stress.random.share"] = from_csv(cs, "share_flagged_at_frozen_cutoff", model="rule: random")

    # Day 20: the score store (Sep 3-8; Sep 3-6 in-sample)
    sm = DOCS / "score_store_manifest.json"
    store = json.loads(sm.read_text(encoding="utf-8"))
    f["store.rows"] = from_json(sm, "rows")
    for key, days in (("in_sample_rows", "in_sample_days"), ("validation_rows", "validation_days")):
        f[f"store.{key}"] = {"v": int(sum(n for d, n in store["rows_per_day"].items() if d in store[days])),
                             "src": f"{_rel(sm)}: rows_per_day summed over {days}"}
    f["store.checksums_match"] = from_json(sm, "validation_checksums_match_frozen")

    # Day 21: the local service (measured in notebooks/22_service.ipynb, written in docs/service.md)
    sd = DOCS / "service.md"
    for key, pattern, what in (
            ("max_k", r"K runs from 1 to ([\d,]+) \|", "largest alert budget"),
            ("overlap_sep07", r"holds (\d+) of the GNN's 100 on Sep 7", "tree v2 top 100 overlap, Sep 7"),
            ("overlap_sep08", r"and (\d+) on Sep 8\. These are scores", "tree v2 top 100 overlap, Sep 8"),
            ("distinct_sep07", r"only ([\d,]+) different scores among", "different GNN scores, Sep 7"),
            ("rows_sep07", r"among the ([\d,]+) account-days of Sep 7", "account-days, Sep 7"),
            ("first_tie_sep07", r"first shared place is place (\d+) on Sep 7", "first shared place, Sep 7"),
            ("reason_ach_share", r"ACH share (\d+) times", "strongest reason ACH share"),
            ("reason_max_ach", r"largest ACH amount (\d+) times", "strongest reason largest ACH amount")):
        f[f"svc.{key}"] = from_text(sd, pattern, what)

    # Day 22: the container (docs/docker.md)
    dd = DOCS / "docker.md"
    for key, pattern, what in (
            ("packages", r"All (\d+) pins are", "pinned packages in the image"),
            ("base_mb", r"\| ([\d.]+) MB compressed", "base image size, compressed"),
            ("runner_ram", r"4 CPUs, (\d+) GB RAM", "GitHub runner memory"),
            ("rehearsal_passed", r"with only those packages: ([\d,]+) passed", "CI rehearsal tests passed")):
        f[f"box.{key}"] = from_text(dd, pattern, what)

    # Day 23: MLflow copy, registry and the ONNX check (docs/mlflow_manifest.json, docs/onnx_*.json)
    mm, oc, od, orule = DOCS / "mlflow_manifest.json", DOCS / "onnx_check.json", DOCS / "onnx_diagnosis.json", DOCS / "onnx_check_rule.json"
    f["ml.runs"] = from_json(mm, "runs_total")
    f["ml.logs"] = computed(len(json.loads(mm.read_text(encoding="utf-8"))["run_logs"]), "number of run_logs", f["ml.runs"])
    f["ml.models"] = computed(len(json.loads(mm.read_text(encoding="utf-8"))["registry"]), "number of registry entries", f["ml.runs"])
    f["ml.all_pass"] = from_json(mm, "all_checks_pass")
    f["onnx.tolerance"] = from_json(orule, "max_abs_diff")
    f["onnx.rows"] = from_json(oc, "rows")
    f["onnx.over"] = from_json(oc, "rows_over_tolerance")
    f["onnx.max_diff"] = from_json(oc, "max_abs_diff_found")
    f["onnx.verdict"] = from_json(oc, "verdict")
    f["onnx.top100_min"] = computed(min(json.loads(oc.read_text(encoding="utf-8"))["top100_overlap_per_day_reported_not_gated"].values()),
                                    "smallest top-100 overlap over the 6 days", f["onnx.rows"])
    f["onnx.converter_gap"] = from_json(od, "max_abs_onnx_vs_lightgbm_on_float32_inputs_all_rows")
    f["onnx.usd_in_rows"] = from_json(od, "columns_changed_by_float32_on_over_rows.usd_in")

    # Day 24: drift (docs/drift_report.json, docs/drift_diagnosis.json, docs/results/drift.csv)
    dr, dg, dcsv = DOCS / "drift_report.json", DOCS / "drift_diagnosis.json", RES / "drift.csv"
    mv, sv_ = "views.train Sep 3-6 vs validation Sep 7-8", "views.model scores, Sep 3-6 (IN-SAMPLE) vs Sep 7-8, reported only"
    f["drift.planted_psi"] = from_json(dr, "self_checks.planted_psi")
    for lab in ("small", "moderate", "large"):
        f[f"drift.{lab}"] = from_json(dr, f"{mv}.psi_labels.{lab}")
    f["drift.ks_notable"] = from_json(dr, f"{mv}.ks_notable")
    f["drift.top_psi"] = from_json(dr, f"{mv}.largest_psi.psi")
    f["drift.score_gnn"] = from_csv(dcsv, "psi", view="model scores, Sep 3-6 (IN-SAMPLE) vs Sep 7-8, reported only", column="score_gnn")
    f["drift.score_tree_v2"] = from_csv(dcsv, "psi", view="model scores, Sep 3-6 (IN-SAMPLE) vs Sep 7-8, reported only", column="score_tree_v2")
    for day, key in (("2022-09-03", "sat"), ("2022-09-05", "mon"), ("2022-09-06", "tue")):
        f[f"drift.{key}.flagged"] = from_json(dg, f"per_training_day.{day}.flagged_columns_mean_psi")
        f[f"drift.{key}.others"] = from_json(dg, f"per_training_day.{day}.other_columns_mean_psi")
        f[f"drift.{key}.columns"] = from_json(dg, f"per_training_day.{day}.columns_moderate_or_large")
        f[f"drift.{key}.rows"] = from_json(dg, f"per_training_day.{day}.active_account_days")

    # Day 26: the local language model (docs/ollama_measure.json)
    om = DOCS / "ollama_measure.json"
    for key in ("gpu_used_before_mib", "gpu_used_with_model_mib", "ollama_ps_size_mib", "fit_line_mib", "gpu_total_mib"):
        f[f"llm.{key}"] = from_json(om, key)
    f["llm.same_text"] = from_json(om, "identical_text_3_runs")
    f["llm.loopback"] = from_json(om, "bind_loopback_only")

    # Days 30-31: the tuning rounds (docs/results/investigator_tuning_log.csv); tuning half only
    tl_ = RES / "investigator_tuning_log.csv"
    for r in (1, 2):
        for key in ("questions", "passed", "routed", "forms_valid", "blocked"):
            f[f"inv.r{r}.{key}"] = from_csv(tl_, key, round=r)
    hs = RES / "investigator_heldout_summary.json"  # the one held-out run (row 37)
    for key in ("questions", "passed", "forms_valid", "routed", "blocked", "rewrites"):
        f[f"inv.h.{key}"] = from_json(hs, key)
    rs = RES / "investigator_rescored_summary.csv"  # the correction of 2026-12-22: two false passes
    for short, run in (("r1", "tuning round 1"), ("r2", "tuning round 2"), ("h", "held-out")):
        for key in ("corrected_passed", "right_tool", "fact_questions"):
            f[f"inv.{short}.{key}"] = from_csv(rs, key, run=run)
    return f


def _tables() -> dict:
    res = RES / "results.csv"
    keep = ["run", "kind", "view", "pr_auc", "pr_auc_low", "pr_auc_high", "f1", "precision_100", "recall_100"]
    views = "view in ['all', 'no hubs']"
    return {
        "floors": table(res, keep, f"kind in ['floor', 'diagnostic'] and {views}"),
        "model": table(res, keep, f"run == '{TREE}' and {views}"),
        "ablations": table(RES / "ablations.csv", ["ablation", "columns", "holdout_pr_auc_all", "validation_pr_auc",
                                                   "validation_pr_auc_low", "validation_pr_auc_high"]),
        "shuffled": table(RES / "day10_checks.csv", ["check", "pr_auc_all", "base_rate", "times_base"],
                          "check.str.startswith('11 shuffled')"),
        "calendar": table(RES / "day10_checks.csv", ["check", "score_day", "pr_auc_all"],
                          "check.str.startswith('7a')"),
        "tuning": table(RES / "tuning_log.csv", ["try", "num_leaves", "min_leaf", "rounds", "pr_auc",
                                                 "pr_auc_low", "pr_auc_high"]),
        "importance": table(RES / "importance.csv", ["column", "gain_share", "contrib_share_validation"],
                            sort="gain_share", head=10),
        "patterns": table(RES / "pattern_breakdown.csv", ["typology", "positives", "share_100", "share_1000"],
                          "view == 'all'", sort="positives"),
        "formats": table(RES / "format_breakdown.csv", ["payment_format", "positives", "share_100", "share_1000"],
                         "view == 'all' and positives > 0", sort="positives"),
        "single_features": table(RES / "feature_scores.csv", ["feature", "high_first", "base_rate"],
                                 "view == 'all' and split == 'validation Sep 7-8'", sort="high_first", head=8),
        "gnn_memory": table(RES / "gnn_memory_real.csv", ["setting", "mode", "graph", "edges", "hidden", "layers",
                                                          "precision", "status", "peak_mib"]),
        "gnn_grid": table(RES / "gnn_runs.csv", ["run_id", "hidden", "layers", "aggr", "lr", "pr_auc", "pr_auc_low",
                                                 "pr_auc_high", "peak_mib"], "kind == 'grid'"),
        "gnn_shuffle": table(RES / "gnn_runs.csv", ["run_id", "kind", "pr_auc"],
                             "kind in ['shuffled', 'shuffled-fixed', 'untrained']"),
        "gnn_tries": table(RES / "gnn_tuning_log.csv", ["try", "hidden", "layers", "aggr", "lr", "pr_auc", "pr_auc_low",
                                                        "pr_auc_high", "pr_auc_new", "seconds", "peak_mib"]),
        "gnn_ablations": table(RES / "gnn_ablations.csv", ["kind", "pr_auc", "pr_auc_low", "pr_auc_high"],
                               "kind.str.startswith('shuffled') == False"),
        "v2_tries": table(RES / "tree_v2_tuning_log.csv", ["try", "pr_auc", "pr_auc_low", "pr_auc_high"]),
        "gnn_patterns": table(RES / "gnn_pattern_breakdown.csv", ["typology", "positives", "share_100", "share_1000"],
                              "view == 'all'", sort="positives"),
    }


def _curve() -> dict:
    src = RES / "explainer_curve.csv"
    t = pd.read_csv(src).sort_values(["view", "k"], kind="stable")
    ks = sorted(int(k) for k in set(t.k))
    views = {}
    for view, d in t.groupby("view", sort=False):
        if [int(k) for k in d.k] != ks:
            raise ValueError(f"{view}: k values differ between views")
        views[view] = {"positives": int(d.positives.iloc[0]),
                       **{c: [_plain(v) for v in d[c]] for c in ("hits", "precision", "recall", "ceiling")}}
    return {"src": _rel(src), "k": ks, "views": {v: views[v] for v in ("all", "no hubs", "new accounts")}}


def _pr() -> dict:
    src = RES / "explainer_pr.csv"
    t = pd.read_csv(src)
    return {"src": _rel(src), "rank": [int(x) for x in t["rank"]],
            "precision": [_plain(x) for x in t.precision],
            "recall": [_plain(x) for x in t.recall]}


def _road() -> list:
    path = DOCS / "history" / "TASKS_release1.md"  # the page is frozen as release 1
    lines = path.read_text(encoding="utf-8").splitlines()
    road, phase = [], None
    for n, line in enumerate(lines, start=1):
        m = re.match(r"- (Day (?:13|14|15|16|17b|17|18))(?: \([^)]*\))?: (.*)", line)
        if m:
            road.append({"id": m.group(1), "title": m.group(1), "text": m.group(2), "src": f"docs/history/TASKS_release1.md line {n}"})
            continue
        m = re.match(r"## (Phase [456]): (.*)", line)
        if m:
            phase = {"id": m.group(1), "title": f"{m.group(1)}: {m.group(2)}", "text": "", "items": [],
                     "src": f"docs/history/TASKS_release1.md line {n}"}
            road.append(phase)
            continue
        if phase is not None and line.startswith("Exit test:"):
            phase["text"] = line
        elif phase is not None and line.startswith("- "):
            phase["items"].append(line[2:])
        elif line.startswith("## "):
            phase = None
    return road


def build() -> dict:
    return {"built_by": "scripts/build_explainer.py", "facts": _facts(), "tables": _tables(),
            "curve": _curve(), "pr": _pr(), "road": _road()}


def render(data: dict) -> str:
    body = json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False)
    return ("// Generated by scripts/build_explainer.py from committed docs/ files. Do not edit by hand.\n"
            f"window.MW_DATA = {body};\n")


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    text = render(build())
    if "--check" in argv:
        same = OUT.exists() and OUT.read_text(encoding="utf-8") == text
        print("data.js is current" if same else "data.js is STALE")
        return 0 if same else 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {_rel(OUT)} ({len(text):,} characters)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
