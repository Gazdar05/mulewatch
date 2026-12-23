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


def test_the_model_card_holds_the_test_tables_and_the_frozen_wording():
    import results_tables

    card, runs = read("model_card_v3.md"), pd.read_csv(RES / "hi_medium_test_runs.csv")
    for table in results_tables.tables("test"):
        assert table in card
    ranges = pd.read_csv(RES / "hi_medium_test_ranges.csv").set_index(["recipe", "day"])["pr_auc"]
    for (recipe, day), v in runs.groupby(["recipe", "day"])["pr_auc"].mean().items():
        assert abs(ranges[recipe, day] - v) < 1e-5
    head = json.loads((RES / "hi_medium_test_headline.json").read_text(encoding="utf-8"))
    assert head["headline"] == "partner" and f'**"{head["wording"]}"**' in card
    assert "ending" not in card.split("## Set-up days")[0] and f"highest single score is {runs['pr_auc'].max():.3f}" in card


def found_by_group(name):
    """Share of the positives found at 50 per 10,000: rings already running, rings new that day, no named pattern."""
    r = pd.read_csv(RES / "hi_medium_test_runs.csv").query("recipe == @name")
    got, new = "recall_50_per_10k_", r["positives_listed"] - r["positives_under_way"]
    new_found = (r[got + "listed"] * r["positives_listed"] - r[got + "under_way"] * r["positives_under_way"]) / new
    return r[got + "under_way"].mean(), new_found.mean(), r[got + "unlisted"].mean()


def test_the_model_card_and_readme_say_what_each_model_finds():
    card = read("model_card_v3.md")
    for name, title in (("tree", "Repaired tree"), ("partner", "Partner tree"), ("gnn", "GNN")):
        assert "| " + " | ".join([title, *(f"{v:.0%}" for v in found_by_group(name))]) + " |" in card
    running, new, none = found_by_group("partner")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"{running:.0%} of the accounts in rings that were already running, {new:.0%} in rings that began that day, and {none:.0%} of those without a named pattern" in readme


def test_the_readme_table_matches_the_test_files():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    ranges = pd.read_csv(RES / "hi_medium_test_ranges.csv").set_index(["recipe", "day"])
    mean = pd.read_csv(RES / "hi_medium_test_runs.csv").groupby("recipe").mean(numeric_only=True)
    days = [f"2022-09-{d}" for d in range(12, 17)]
    for name, title in (("partner", "Tree with partner columns"), ("gnn", "Graph neural network"), ("tree", "Repaired tree")):
        a, m = ranges.loc[(name, "all days")], mean.loc[name]
        want = " | ".join([f"| {title}", f"{a.pr_auc:.3f} ({a.low:.3f}-{a.high:.3f})", *(f"{ranges.loc[(name, d), 'pr_auc']:.3f}" for d in days),
                           f"{m.precision_50_per_10k:.2f} / {m.recall_50_per_10k:.2f}", f"{m.f1:.3f} |"])
        assert want in readme, want
    d = pd.read_csv(RES / "hi_medium_test_differences.csv").set_index(["pair", "day"])
    for pair in ("partner minus tree", "gnn minus partner"):
        x = d.loc[(pair, "all days")]
        assert f"{x.difference:+.3f} ({x.low:+.3f} to {x.high:+.3f})" in readme, pair


def test_the_model_card_quotes_what_the_partner_tree_finds():
    m = pd.read_csv(RES / "hi_medium_setup_report.csv").query("recipe == 'partner'").mean(numeric_only=True)
    under_way, new, listed, unlisted = (f"{m[f'recall_50_per_10k_{k}']:.0%}" for k in ("under_way", "new", "listed", "unlisted"))
    card = read("model_card_v3.md")
    assert f"finds {under_way} of the positives in rings that began on an earlier day, but {new} of the others" in card
    assert f"in a named pattern it finds {listed}, of those without one {unlisted}" in card


def test_the_corrected_split_separates_new_rings_from_no_named_pattern():
    r = pd.read_csv(RES / "hi_medium_setup_report.csv").query("recipe == 'partner'")
    got, new = "recall_50_per_10k_", r["positives_listed"] - r["positives_under_way"]
    new_found = (r[got + "listed"] * r["positives_listed"] - r[got + "under_way"] * r["positives_under_way"]) / new
    assert f"already running {r[got + 'under_way'].mean():.0%}, new that day {new_found.mean():.0%}, no named pattern {r[got + 'unlisted'].mean():.0%}" in read("model_card_v3.md")
    t = pd.read_csv(RES / "compare_test.csv").query("model == 'GNN'").set_index("view")
    named_new, found = t.loc["other", "positives"] - t.loc["unlisted", "positives"], t.loc["other", "hits_100"] - t.loc["unlisted", "hits_100"]
    assert f"{found:.0f} of {named_new:.0f} ({found / named_new:.0%}) in named patterns that began on the test days" in read("model_card_v2.md")
    assert f"{t.loc['unlisted', 'hits_100']:.0f} of {t.loc['unlisted', 'positives']:.0f} without a named pattern" in read("model_card_v2.md")


def test_the_model_card_and_checklist_match_the_drift_and_rehearsal_files():
    d = pd.read_csv(RES / "hi_medium_drift.csv")
    friday = d[d["view"] == "weekdays against Friday Sep 9"]
    assert f"{(friday['psi_label'] == 'large').sum()} of {len(friday)} columns moved a lot" in read("model_card_v3.md")
    r = pd.read_csv(RES / "hi_medium_rehearsal.csv")
    assert len(r) == 12 + 27 and r["same"].all() and r["largest_difference"].dropna().eq(0).all()
    assert "- [x] The rehearsal on Sep 9-11 gives the saved numbers" in read("hi_medium_opening_checklist.md")
