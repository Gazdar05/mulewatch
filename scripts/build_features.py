"""Build the Day 6 features for train and validation: data/features/*.parquet (not committed) and
docs/feature_manifest.json (committed).

Run:  .venv/Scripts/python scripts/build_features.py     (after scripts/build_splits.py)
Prints checks against numbers measured separately in Day 6 Stage A. There is deliberately no
option here to build the test or stress parts.
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mulewatch import baselines, db, features, splits  # noqa: E402

FILES = dict(out_dir=ROOT / "data" / "splits", manifest_path=ROOT / "docs" / "split_manifest.json")
SAVED = dict(features_dir=ROOT / "data" / "features", manifest_path=ROOT / "docs" / "feature_manifest.json")
# Stage A measured max_usd_ach as 0.0188 with self-transfers included; the approved definition
# leaves them out, which gives 0.0196 (checked both ways on Day 6).
EXPECTED_SCORES = {"partners": 0.0097, "max_usd_ach": 0.0196, "new_partners": 0.0148, "max_match": 0.0120}


def main() -> int:
    ok = True

    def check(what, got, want, close=0.0):
        nonlocal ok
        good = abs(got - want) <= close
        ok &= good
        print("OK " if good else "BAD", f"{what}: {got:,.10g}", "" if good else f"(expected {want:,})")

    con = db.connect(ROOT / "data" / "mulewatch.duckdb", read_only=True)
    rates = features.fit_rates(con, **FILES)
    print("US dollars per unit, learned from TRAIN:", {c: float(f"{v:.6g}") for c, v in rates.items()})
    frames = {part: features.build_features(con, part, rates, **FILES) for part in features.BUILT_PARTS}
    m = features.save_features(con, frames, rates, splits.verify(**FILES)["account_days"], **SAVED)
    print("checksums:", {p: v["checksum"][:16] for p, v in m["parts"].items()}, "\n")

    learn, val = (features.load_features(p, **SAVED) for p in features.BUILT_PARTS)
    truth = baselines.truth(con, "train", **FILES).merge(learn[["node_id", "day"]])
    check("train rows", len(frames["train"]), 1_534_411)
    check("train rows learned from (Sep 3-6)", len(learn), 743_890)
    check("positives among them", int(truth["label"].sum()), 2_843)
    check("validation rows", len(val), 450_244)

    con.register("part_transactions", splits.load_split("validation", **FILES)["transactions"])
    con.register("fx_rates", pd.DataFrame({"currency": list(rates), "usd": list(rates.values())}))
    check("worst conversion error on validation, %", 100 * db.run(con, "features_fx_check")["worst_error"][0], 0.0095, 0.00006)

    day5 = baselines.rule_scores(con, "validation", **FILES)
    mine = {"transfers today": val["out_count"] + val["in_count"] + val["self_count"],
            "counterparties today": val["partners"], "ACH count": val["ach_out"] + val["ach_in"],
            "ACH share": val["ach_share"]}
    for rule, values in mine.items():
        check(f"rows that differ from the Day 5 rule '{rule}'", int((day5[rule]["score"] != values).sum()), 0)

    joined = learn.merge(truth, on=["node_id", "day"])
    joined = joined[~joined["is_hub"]]
    labels = joined["label"].to_numpy()
    scores = features.single_feature_scores(joined[list(features.FEATURES)], labels)
    by = scores.set_index("feature")["pr_auc"]
    total_ach = features.single_feature_scores((joined["ach_out"] + joined["ach_in"]).to_frame("ach"), labels)
    check("ACH count alone, PR-AUC", total_ach["pr_auc"][0], 0.0302, 0.0001)
    for name, want in EXPECTED_SCORES.items():
        check(f"{name} alone, PR-AUC", by[name], want, 0.0001)
    check(f"features above the {features.ALARM} alarm", int(scores["alarm"].sum()), 0)

    print(f"\nEach feature alone, TRAIN Sep 3-6 without hubs (guessing = {labels.mean():.4f}):")
    print(scores.drop(columns="alarm").sort_values("pr_auc", ascending=False).to_string(index=False, float_format="{:.4f}".format))
    print("\nMean per day (empty values left out), to see drift:")
    both = pd.concat([features.daily_profile(f) for f in frames.values()])
    both["day"] = both["day"].dt.strftime("%b %d")
    print(both.pivot(index="feature", columns="day", values="mean").loc[list(features.FEATURES)].to_string(float_format="{:,.3g}".format))
    print("\nAll checks passed." if ok else "\nSOME CHECKS FAILED: stop and explain.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
