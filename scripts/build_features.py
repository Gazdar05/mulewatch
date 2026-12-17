"""Build the features (Day 6: 30, Day 7: 6 more, Day 8: 4 more) for train and validation: data/features/*.parquet
(not committed) and docs/feature_manifest.json (committed).

Run:  .venv/Scripts/python scripts/build_features.py     (after scripts/build_splits.py)
Prints checks against numbers measured separately in the Stage A of Days 6, 7 and 8, the proof that
the 30 Day 6 columns and the 36 Day 6-7 columns did not change, and a score table for every new feature. There is
deliberately no option here to build the test or stress parts.
"""

import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mulewatch import baselines, db, features, metrics, splits  # noqa: E402

FILES = dict(out_dir=ROOT / "data" / "splits", manifest_path=ROOT / "docs" / "split_manifest.json")
SAVED = dict(features_dir=ROOT / "data" / "features", manifest_path=ROOT / "docs" / "feature_manifest.json")
SCORES_CSV = ROOT / "docs" / "results" / "feature_scores.csv"
# Fingerprints of the 30 Day 6 columns, taken from the manifest committed on Day 6 (commit b96b4dd).
DAY6 = {"train": "0481ae6a6542cc511e20edee027dcdf62867aeb12b962c02ded981c2104936d6",
        "validation": "82227b034ff1deecaed56c22d0ad1dda38c92b4c6cdedf41ed55cdd7f3fa0507"}
# Stage A measured max_usd_ach as 0.0188 with self-transfers included; the approved definition
# leaves them out, which gives 0.0196 (checked both ways on Day 6).
EXPECTED_DAY6 = {"partners": 0.0097, "max_usd_ach": 0.0196, "new_partners": 0.0148, "max_match": 0.0120}
# Day 7 Stage A, TRAIN Sep 3-6 without hubs, high value first. The new match_gap_minutes was not scored then.
EXPECTED_DAY7 = {"best_match_today": 0.0095, "best_match_3d": 0.0244, "max_in_60min": 0.0071,
                 "median_gap_minutes": 0.0051, "bank_size_bin": 0.0039}
# Fingerprints of the 36 Day 6-7 columns, taken from the manifest committed on Day 7 (commit 2342f98).
DAY7 = {"train": "c094dd1349fea7e2ad3eb7763a151d3cf18d6f58957c84eab0bcc0d1ba0c040a",
        "validation": "dc9e153ba15a8fe93ac60b49e78a131611cbd10c4a427e0c5d718b976b789e1b"}
# Day 8 Stage A, TRAIN Sep 3-6 without hubs, high value first (validation was not read then).
EXPECTED_DAY8 = {"in_partners_3d": 0.0125, "two_way_partners_3d": 0.0092, "max_shared_middles_in": 0.0086, "cycles3_3d": 0.0085}
NEW = features.FEATURES[30:]
NEW8 = features.FEATURES[36:]


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def main() -> int:
    ok = True
    started = time.perf_counter()

    def check(what, got, want, close=0.0):
        nonlocal ok
        good = abs(got - want) <= close
        ok &= good
        print("OK " if good else "BAD", f"{what}: {got:,.10g}", "" if good else f"(expected {want:,})")

    con = db.connect(ROOT / "data" / "mulewatch.duckdb", read_only=True)
    rates = features.fit_rates(con, **FILES)
    banks = features.fit_bank_sizes(con, **FILES)
    print(f"Bank sizes: {len(banks):,} banks counted on Sep 1-2 (a counting window, not training rows); "
          f"banks per bin {banks['size_bin'].value_counts().sort_index().to_dict()}")
    frames, seconds = {}, {}
    for part in features.BUILT_PARTS:
        t0 = time.perf_counter()
        frames[part] = features.build_features(con, part, rates, banks, **FILES)
        seconds[part] = time.perf_counter() - t0
    print("Build time (seconds):", {p: round(s, 1) for p, s in seconds.items()})
    m = features.save_features(con, frames, rates, banks, splits.verify(**FILES)["account_days"], **SAVED)
    print("checksums:", {p: v["checksum"][:16] for p, v in m["parts"].items()}, "\n")

    print("The 30 Day 6 columns, fingerprint of the new files against the Day 6 manifest:")
    for part in features.BUILT_PARTS:
        same = m["parts"][part]["day6_checksum"] == DAY6[part]
        ok &= same
        print("OK " if same else "BAD", f"{part}: {m['parts'][part]['day6_checksum'][:20]}... == Day 6 {DAY6[part][:20]}...", "" if same else "CHANGED")

    print("\nThe 36 Day 6-7 columns, fingerprint of the new files against the Day 7 manifest:")
    for part in features.BUILT_PARTS:
        same = m["parts"][part]["day7_checksum"] == DAY7[part]
        ok &= same
        print("OK " if same else "BAD", f"{part}: {m['parts'][part]['day7_checksum'][:20]}... == Day 7 {DAY7[part][:20]}...", "" if same else "CHANGED")

    learn, val = (features.load_features(p, **SAVED) for p in features.BUILT_PARTS)
    features.load_bank_sizes(**SAVED)
    t_truth, v_truth = baselines.truth(con, "train", **FILES), baselines.truth(con, "validation", **FILES)
    check("train rows", len(frames["train"]), 1_534_411)
    check("train rows learned from (Sep 3-6)", len(learn), 743_890)
    check("positives among them", int(t_truth.merge(learn[["node_id", "day"]])["label"].sum()), 2_843)
    check("validation rows", len(val), 450_244)

    day5 = baselines.rule_scores(con, "validation", **FILES)
    mine = {"transfers today": val["out_count"] + val["in_count"] + val["self_count"],
            "counterparties today": val["partners"], "ACH count": val["ach_out"] + val["ach_in"],
            "ACH share": val["ach_share"]}
    for rule, values in mine.items():
        check(f"rows that differ from the Day 5 rule '{rule}'", int((day5[rule]["score"] != values).sum()), 0)

    train_data = learn.merge(t_truth, on=["node_id", "day"])
    val_data = val.merge(v_truth, on=["node_id", "day"])
    tables = {"train Sep 3-6": features.score_table(train_data), "validation Sep 7-8": features.score_table(val_data)}
    tr = tables["train Sep 3-6"].query("view == 'no hubs'").set_index("feature")["high_first"]
    for name, want in EXPECTED_DAY6.items():
        check(f"{name} alone, TRAIN PR-AUC without hubs", tr[name], want, 0.0001)
    for name, want in EXPECTED_DAY7.items():
        check(f"{name} alone, TRAIN PR-AUC without hubs", tr[name], want, 0.0001)
    for name, want in EXPECTED_DAY8.items():
        check(f"{name} alone, TRAIN PR-AUC without hubs", tr[name], want, 0.0001)
    alarms = sum(int((t[["high_first", "low_first"]].max(axis=1) > features.ALARM).sum()) for t in tables.values())
    check(f"feature-and-view scores above the {features.ALARM} alarm", alarms, 0)

    print("\nEach new feature alone, PR-AUC (guessing = the base rate). 'high' = high value first, 'low' = low value first.")
    print("Choose or drop nothing from the validation table: it is reported only.")
    for split, t in tables.items():
        w = t[t["feature"].isin(NEW)].pivot(index="feature", columns="view", values=["high_first", "low_first"]).loc[list(NEW)]
        base = t[t["feature"] == NEW[0]].set_index("view")["base_rate"]
        pos = t[t["feature"] == NEW[0]].set_index("view")["positives"]
        print(f"\n{split}: base rate " + ", ".join(f"{v} {base[v]:.4f} ({pos[v]:,} positives)" for v in base.index))
        print(w.round(4).to_string())

    print("\nValidation, 95% range for best_match_3d (Day 7) and the four Day 8 features, same method as Day 5 (200 re-draws of the accounts). Reported only:")
    for name in ("best_match_3d", *NEW8):
        for label, d in (("with hubs", val_data), ("without hubs", val_data[~val_data["is_hub"]])):
            frame = d[["node_id", "day", "label"]].assign(score=d[name].fillna(-1.0))
            b = metrics.bootstrap(frame)
            print(f"  {name:22} {label:13} PR-AUC {metrics.pr_auc(frame['label'], frame['score']):.4f} "
                  f"(95% range {b['pr_auc_low']:.4f}-{b['pr_auc_high']:.4f}); guessing {frame['label'].mean():.4f}")

    print("\nEmpty share, TRAIN Sep 3-6 and validation (empty = no answer, never 0):")
    empty = pd.DataFrame({"train": learn[list(NEW)].isna().mean(), "validation": val[list(NEW)].isna().mean()})
    print((100 * empty).round(1).to_string())
    print("\nMean per day (empty values left out), to see drift:")
    both = pd.concat([features.daily_profile(f[["node_id", "day", *NEW]]) for f in frames.values()])
    both["day"] = both["day"].dt.strftime("%b %d")
    print(both.pivot(index="feature", columns="day", values="mean").loc[list(NEW)].to_string(float_format="{:,.3g}".format))

    commit = git("rev-parse", "--short", "HEAD")
    out = pd.concat([t.assign(split=s) for s, t in tables.items()], ignore_index=True)
    out.insert(0, "git_commit", commit)
    out.insert(1, "split_checksum", splits.verify(**FILES)["account_days"][:16])
    SCORES_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(SCORES_CSV, index=False, float_format="%.6g", lineterminator="\n")
    print(f"\nSaved {len(out)} rows to {SCORES_CSV.relative_to(ROOT).as_posix()}; total run time {time.perf_counter() - started:.0f} s")
    print("All checks passed." if ok else "SOME CHECKS FAILED: stop and explain.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
