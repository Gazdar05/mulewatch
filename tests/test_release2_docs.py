"""Numbers quoted in the release 2 documents equal the saved result files."""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "docs" / "results"
sys.path.insert(0, str(ROOT / "scripts"))
read = lambda name: (ROOT / "docs" / name).read_text(encoding="utf-8")


def test_the_data_card_matches_the_hi_medium_manifest():
    m, card = json.loads(read("hi_medium_manifest.json")), read("data_card.md")
    c = m["counts"]
    for text in (f"| Transfers | {c['transfers']:,} |", f"| Laundering transfers, whole file | {c['laundering']:,} |",
                 f"| Accounts active up to Sep 16 | {c['accounts']:,} |",
                 f"{c['transfers_after_end']:,}, of which {c['laundering_after_end']:,} are laundering",
                 f"| {m['hubs']}, the quietest with {m['hub_busiest_day_lowest']:,} on its busiest day |",
                 f"- {m['accounts_between_40_and_200']} accounts sent between 40 and 200"):
        assert text in card, text
    assert not any(m["empty_values"].values()) and "| Empty values | none |" in card


def test_the_model_card_matches_the_leak_checks():
    card = read("model_card_v3.md")
    top = pd.read_csv(RES / "hi_medium_single_columns.csv").sort_values("best").iloc[-1]
    assert f"highest {top['best']:.3f} (`{top['column']}`)" in card
    s = pd.read_csv(RES / "hi_medium_shuffled.csv")
    assert f"average {s['pr_auc'].mean():.5f}, line {2 * s['base_rate'].iloc[0]:.5f} |" in card
    assert len(s) == 20 and f"worst shuffled run scores {s['pr_auc'].max():.3f}" in card
    g, frozen = pd.read_csv(RES / "hi_medium_shuffled_gnn.csv"), json.loads(read("hi_medium_frozen.json"))["recipes"]["gnn"]
    runs = pd.read_csv(RES / "hi_medium_setup_runs.csv")
    real = runs[(runs["recipe"] == "gnn") & (runs["length"] == frozen["length"]) & (runs["day"] == "2022-09-11")]["pr_auc"]
    line = 2 * g["base_rate"].iloc[0]
    assert len(g) == 3 and set(g["length"]) == {frozen["length"]} and g["pr_auc"].mean() < line and real.min() > g["pr_auc"].max()
    assert f"passed: average {g['pr_auc'].mean():.5f}, line {line:.5f}, highest {g['pr_auc'].max():.4f}, lowest real GNN {real.min():.3f}" in card


def test_the_model_card_matches_the_development_scores():
    r = pd.read_csv(RES / "release2_dev_runs.csv")
    mean = lambda recipe, setting: r[(r["recipe"] == recipe) & (r["setting"] == setting) & (r["day"] == "2022-09-05")]["pr_auc"].mean()
    assert f"it scored {mean('gnn', 'G4'):.2f} on HI-Small Sep 5, against {mean('partner', 'P1'):.2f}" in read("model_card_v3.md")


def test_the_model_card_holds_the_generated_tables():
    import results_tables

    card, runs = read("model_card_v3.md"), pd.read_csv(RES / "hi_medium_setup_report.csv")
    for table in results_tables.tables("setup"):
        assert table in card
    # the ranges file and the per-seed file are written separately: they must tell the same story
    ranges = pd.read_csv(RES / "hi_medium_setup_ranges.csv").set_index(["recipe", "day"])["pr_auc"]
    for (recipe, day), v in runs.groupby(["recipe", "day"])["pr_auc"].mean().items():
        assert abs(ranges[recipe, day] - v) < 1e-5


def test_the_test_days_stay_pending_until_they_are_opened():
    if not (RES / "hi_medium_test_runs.csv").exists():
        assert "## Results on the test days (HI-Medium Sep 12-16)\n**Pending.**" in read("model_card_v3.md")


def test_the_model_card_quotes_what_the_partner_tree_finds():
    m = pd.read_csv(RES / "hi_medium_setup_report.csv").query("recipe == 'partner'").mean(numeric_only=True)
    under_way, new, listed, unlisted = (f"{m[f'recall_50_per_10k_{k}']:.0%}" for k in ("under_way", "new", "listed", "unlisted"))
    card = read("model_card_v3.md")
    assert f"finds {under_way} of the positives in rings that began on an earlier day, but {new} of the others" in card
    assert f"in a named pattern it finds {listed}, of those without one {unlisted}" in card


def test_the_model_card_and_checklist_match_the_drift_and_rehearsal_files():
    d = pd.read_csv(RES / "hi_medium_drift.csv")
    friday = d[d["view"] == "weekdays against Friday Sep 9"]
    assert f"{(friday['psi_label'] == 'large').sum()} of {len(friday)} columns moved a lot" in read("model_card_v3.md")
    r = pd.read_csv(RES / "hi_medium_rehearsal.csv")
    assert len(r) == 12 + 27 and r["same"].all() and r["largest_difference"].dropna().eq(0).all()
    assert "- [x] The rehearsal on Sep 9-11 gives the saved numbers" in read("hi_medium_opening_checklist.md")
