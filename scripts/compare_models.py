"""Day 18: the GNN, tree v1 and tree v2 on the same rows, labels and metrics. Rules: docs/day18_checklist.md.

  .venv/Scripts/python scripts/compare_models.py rehearse
      Everything below on the VALIDATION days, through the same code. It must reproduce every recorded
      number, and nothing about the locked days is touched. Logged in docs/validation_use_log.md.
  .venv/Scripts/python scripts/compare_models.py final --reason "Zayyan approved the unlock on <date>"
      The one opening of the locked days, for all models together. ONLY after Zayyan's own approval.
      It opens nothing unless: a reason is given, the unlock log is empty, the code and docs are committed,
      the protected files are unchanged, the three model files have their frozen sha256, and the
      rehearsal passed with these same model files.
Nothing is chosen here: every cut-off was frozen on validation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import check_protected  # noqa: E402
import gnn_validation as gv  # noqa: E402
import train_gnn as tg  # noqa: E402
import train_tree as tt  # noqa: E402
from mulewatch import baselines, compare, db, features, gnn, graph, metrics, model, report, splits  # noqa: E402

RES = ROOT / "docs" / "results"
REHEARSAL = ROOT / "docs" / "day18_rehearsal.json"
UNLOCK_LOG = ROOT / "docs" / "test_unlock_log.md"
V1_MANIFEST, V2_MANIFEST = ROOT / "docs" / "model_manifest.json", ROOT / "docs" / "tree_v2_manifest.json"
GNN, V1, V2 = "GNN", "tree v1", "tree v2"
V1_RUN = "tree 15/200 (all 40)"
HISTORY = {"validation": ("train", "validation"), "test": ("train", "validation", "test"),
           "stress": ("train", "validation", "test", "stress")}


# ---------------------------------------------------------------- pure parts

def fill_unexpected_empty(rows: pd.DataFrame, transforms: dict) -> tuple[pd.DataFrame, dict]:
    """A column that was never empty on TRAIN has no 'empty' flag, and graph.node_matrix stops on it.
    On later days such a value gets the TRAIN average (0 after scaling); how often is reported. The trees
    keep it empty, as LightGBM can. Written before the locked days are opened, so no crash can force a
    second look at them."""
    out, filled = rows.copy(), {}
    for c in features.FEATURES:
        if c not in graph.EMPTY_COLUMNS and out[c].isna().any():
            m = transforms["mean"][c]
            filled[c] = int(out[c].isna().sum())
            out[c] = out[c].fillna(m if c in graph.NOT_LOGGED else np.sign(m) * np.expm1(abs(m)))
    return out, filled


def differences(got: pd.DataFrame, recorded: pd.DataFrame, runs: dict, columns=("pr_auc",), close: float = 5e-6) -> list[str]:
    """Where a rehearsal number is not the recorded one (results.csv keeps 6 digits)."""
    out = []
    for name, run in runs.items():
        want = recorded[(recorded["run"] == run) & (recorded["part"] == "validation")].set_index("view")
        have = got[got["model"] == name].set_index("view")
        if not len(want) or set(want.index) - set(have.index):
            out.append(f"{name}: views differ from the recorded run {run!r}")
            continue
        for view in want.index:
            for c in columns:
                a, b = have.loc[view, c], want.loc[view, c]
                if not (pd.isna(a) and pd.isna(b)) and not abs(a - b) <= close * max(1.0, abs(b)):
                    out.append(f"{name}, {view}, {c}: {a:.6f} now, {b:.6f} recorded")
    return out


def rule_cutoffs(truth: pd.DataFrame, rules: dict) -> dict:
    """The F1 cut-off of each simple rule, chosen on the VALIDATION rows in full precision, the way
    scripts/run_baselines.py chose it. The copy in results.csv keeps only 6 digits, which can leave out
    accounts tied at exactly the cut-off (found by the rehearsal on 2026-12-21: the ACH share rule)."""
    return {name: metrics.best_f1(*(lambda f: (f["label"], f["score"]))(metrics.join_scores(truth, s)))[1]
            for name, s in rules.items()}


def not_ready(reason, unlock_entries: int, dirty: list, protected: list, models_ok: bool, rehearsal_ok: bool) -> list[str]:
    """Every condition that must hold before the one opening. Empty = ready."""
    out = []
    if not (reason or "").strip():
        out.append("no reason given: the unlock needs Zayyan's approval in words")
    if unlock_entries:
        out.append(f"the unlock log already has {unlock_entries} entries: the locked days are opened once")
    if dirty:
        out.append(f"commit first, uncommitted files: {dirty}")
    out += list(protected)
    if not models_ok:
        out.append("a model file does not have its frozen sha256")
    if not rehearsal_ok:
        out.append("the rehearsal did not pass with these model files: run the rehearse step")
    return out


# ---------------------------------------------------------------- inputs and scores of one part

def manifests() -> dict:
    return {GNN: json.loads(gv.MANIFEST.read_text(encoding="utf-8")), V1: json.loads(V1_MANIFEST.read_text(encoding="utf-8")),
            V2: json.loads(V2_MANIFEST.read_text(encoding="utf-8"))}


def model_path(manifest: dict) -> Path:
    return ROOT / manifest["model_file"].split(" ")[0]


def model_shas(m: dict) -> dict:
    return {name: hashlib.sha256(model_path(x).read_bytes()).hexdigest() for name, x in m.items()}


def part_inputs(con, part: str, **load) -> dict:
    """Features, edges (with their history), labels and reporting tags of one part, built by the same
    code for every part. The saved TRAIN rates and bank sizes are used unchanged."""
    import build_graph as bg

    fm = json.loads(Path(tg.SAVED["manifest_path"]).read_text(encoding="utf-8"))
    rows = features.build_features(con, part, fm["usd_rates"], features.load_bank_sizes(**tg.SAVED), **tg.FILES, **load)
    truth = baselines.truth(con, part, **tg.FILES, **load)
    edges = [bg.read_edges(p) if p in ("train", "validation") else graph.part_edges(con, p, fm["usd_rates"], **tg.FILES, **load)
             for p in HISTORY[part]]
    return {"rows": rows, "truth": truth, "edges": pd.concat(edges, ignore_index=True),
            "tags": report.positive_tags(con, part, **tg.FILES, **load),
            "rules": baselines.rule_scores(con, part, **tg.FILES, **load)}


def score_models(data: dict, m: dict) -> tuple[dict, dict]:
    """{model: node_id, day, score} for the three frozen models, and what had to be filled for the GNN."""
    import lightgbm as lgb

    scaling = json.loads(tg.GRAPH_MANIFEST.read_text(encoding="utf-8"))
    rows, filled = fill_unexpected_empty(data["rows"], scaling["scaling"])
    cfg = m[GNN]["config"]
    net = gnn.load_model(model_path(m[GNN]), cfg, m[GNN]["model_sha256"]).to("cuda")
    parts = []
    for day in sorted(pd.to_datetime(rows["day"]).unique()):  # one day graph at a time
        g = gv.validation_graph(data["edges"], rows, scaling["scaling"], day, scaling["node_count"])
        parts.append(gv.score_frame([g], [gnn.score(net, g, cfg, device="cuda")]))
    trees = {name: lgb.Booster(model_file=str(model_path(m[name]))) for name in (V1, V2)}
    return {GNN: pd.concat(parts, ignore_index=True),
            V1: model.score(trees[V1], data["rows"], m[V1]["columns"]),  # its cut-off is on the probability
            V2: model.score(trees[V2], data["rows"], m[V2]["columns"], raw=True)}, filled


def run_part(con, part: str, m: dict, known, rule_cut: dict, **load) -> dict:
    """Every table of one part. Nothing is chosen: the cut-offs come from the manifests and results.csv."""
    t0 = time.perf_counter()
    data = part_inputs(con, part, **load)
    print(f"  {part}: inputs built in {time.perf_counter() - t0:.0f} s", flush=True)
    scores, filled = score_models(data, m)
    print(f"  {part}: models scored, {time.perf_counter() - t0:.0f} s so far", flush=True)
    cutoffs = {name: m[name]["f1_cutoff"] for name in scores}
    for rule, s in data["rules"].items():
        scores[f"rule: {rule}"] = s
        cutoffs[f"rule: {rule}"] = rule_cut[rule]
    head = m[V2]["headline_rule"]["headline_tree"]
    out = {"scores": scores, "filled": filled, "headline_tree": f"tree {head}", "data": data}
    if part == "stress":
        out["stress"] = pd.DataFrame([{"model": n, "positives": int(data["truth"]["label"].sum()),
                                       "share_flagged_at_frozen_cutoff": metrics.stress_recall(data["truth"], s, cutoffs[n])}
                                      for n, s in scores.items()])
        return out
    out["table"] = compare.evaluate_all(data["truth"], scores, cutoffs, part, known)
    print(f"  {part}: tables done, {time.perf_counter() - t0:.0f} s so far", flush=True)
    pairs = [(GNN, V1), (GNN, V2), (V2, V1)]
    no_hubs = data["truth"][~data["truth"]["is_hub"]]
    keys = no_hubs[["node_id", "day"]]
    rows = []
    for a, b in pairs:
        for view, truth, pick in (("all", data["truth"], lambda s: s), ("no hubs", no_hubs, lambda s: s.merge(keys, on=["node_id", "day"]))):
            d = compare.paired_difference(truth, pick(scores[a]), pick(scores[b]))
            rows.append({"a": a, "b": b, "view": view, **d, "verdict": compare.verdict(d["low"], d["high"], a, b)})
    out["paired"] = pd.DataFrame(rows)
    print(f"  {part}: paired differences done, {time.perf_counter() - t0:.0f} s so far", flush=True)
    out["breakdowns"] = {n: report.breakdowns(metrics.join_scores(data["truth"], scores[n]), data["tags"], known) for n in (GNN, V1, V2)}
    return out


def known_accounts(con) -> set:
    learned = baselines.truth(con, "train", **tg.FILES)
    return model.known_accounts(learned[learned["day"] >= model.LEARN_START])


def save(out: dict, part: str) -> None:
    def write(frame, name):
        frame.to_csv(RES / name, index=False, float_format="%.6g", lineterminator="\n")

    write(out["table"], f"compare_{part}.csv")
    write(out["paired"], f"compare_{part}_paired.csv")
    for kind in ("pattern_breakdown", "format_breakdown", "budget_curve"):
        write(pd.concat([b[kind].assign(model=n) for n, b in out["breakdowns"].items()], ignore_index=True), f"compare_{part}_{kind}.csv")


def show(out: dict) -> None:
    t = out["table"][out["table"]["view"] == "all"]
    print(t[["model", "rows", "positives", "pr_auc", "pr_auc_low", "pr_auc_high", "f1", "precision_100", "recall_100", "ceiling_100"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(out["paired"].to_string(index=False, float_format=lambda x: f"{x:+.4f}"))


# ---------------------------------------------------------------- the two steps

def step_rehearse() -> None:
    start = time.perf_counter()
    m = manifests()
    shas = model_shas(m)
    recorded = pd.read_csv(tt.RESULTS_CSV)
    tg.setup_gpu()
    con = db.connect(ROOT / "data" / "mulewatch.duckdb", read_only=True)
    gv.log_read("Day 18 preparation, rehearsal", "Validation transfers, features, truth and tags, with the three frozen models and the Day 5 rules",
                "The Day 18 script run on validation: it must reproduce every recorded number (`compare_validation*.csv`)", "No")
    val_truth = baselines.truth(con, "validation", **tg.FILES)
    cuts = rule_cutoffs(val_truth, baselines.rule_scores(con, "validation", **tg.FILES))
    out = run_part(con, "validation", m, known_accounts(con), cuts)
    runs = {GNN: m[GNN]["run_name"], V1: V1_RUN, V2: m[V2]["run_name"]}
    runs |= {n: n.removeprefix("rule: ") for n in out["scores"] if n.startswith("rule: ")}
    found = differences(out["table"], recorded, runs, ("pr_auc", "f1", "hits_100", "recall_100", "recall_200"))
    fm = json.loads(Path(tg.SAVED["manifest_path"]).read_text(encoding="utf-8"))
    if features._checksum(out["data"]["rows"]) != fm["parts"]["validation"]["checksum"]:
        found.append("the rebuilt validation features differ from the saved ones")
    for n, key in ((GNN, "validation_score_checksum"), (V2, "validation_score_checksum"), (V1, "validation_score_checksum")):
        if model.score_checksum(out["scores"][n]) != m[n][key]:
            found.append(f"{n}: the validation scores differ from the frozen checksum")
    found += [f"{n}: sha256 differs from its manifest" for n in m if shas[n] != m[n]["model_sha256"]]
    save(out, "validation")
    show(out)
    result = {"passed": not found, "problems": found, "model_sha256": shas, "headline_tree": out["headline_tree"],
              "filled_empty_values": out["filled"], "seconds": round(time.perf_counter() - start, 1),
              "written_on": str(date.today())} | tt.stamp()
    REHEARSAL.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=1))
    if found:
        raise SystemExit("REHEARSAL FAILED")


def step_final(reason: str | None) -> None:
    m = manifests()
    shas = model_shas(m)
    rehearsal = json.loads(REHEARSAL.read_text(encoding="utf-8")) if REHEARSAL.exists() else {}
    problems = not_ready(
        reason, check_protected.unlock_entries(UNLOCK_LOG.read_text(encoding="utf-8")),
        [x[3:] for x in tg.git("status", "--porcelain", "--", "src", "scripts", "configs", "docs", "tests").splitlines()],
        check_protected.problems("85ffe03"), all(shas[n] == m[n]["model_sha256"] for n in m),
        bool(rehearsal.get("passed")) and rehearsal.get("model_sha256") == shas)
    if problems:
        raise SystemExit("NOT OPENED:\n- " + "\n- ".join(problems))
    tg.setup_gpu()
    con = db.connect(ROOT / "data" / "mulewatch.duckdb", read_only=True)
    known = known_accounts(con)
    cuts = rule_cutoffs(baselines.truth(con, "validation", **tg.FILES), baselines.rule_scores(con, "validation", **tg.FILES))
    load = {"unlock_reason": reason, "log_path": UNLOCK_LOG}
    with compare.opened_once():
        out = run_part(con, "test", m, known, cuts, **load)
        save(out, "test")
        show(out)
        stress = run_part(con, "stress", m, known, cuts, **load)
    stress["stress"].to_csv(RES / "compare_stress.csv", index=False, float_format="%.6g", lineterminator="\n")
    print(stress["stress"].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("headline tree:", out["headline_tree"], "| filled empty values:", out["filled"], stress["filled"])


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["rehearse", "final"])
    p.add_argument("--reason", help="final only: Zayyan's approval in words; it goes into docs/test_unlock_log.md")
    a = p.parse_args()
    if a.step == "rehearse":
        step_rehearse()
    else:
        step_final(a.reason)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
