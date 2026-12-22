"""The README's result table equals the saved result files, to the decimals shown."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "docs" / "results"
README = (ROOT / "README.md").read_text(encoding="utf-8")
NAMES = {"Graph neural network": "GNN", "Tree v2": "tree v2", "Tree v1": "tree v1"}


def test_the_results_table_matches_compare_test():
    t = pd.read_csv(RES / "compare_test.csv").set_index(["model", "view"])
    for name, model in NAMES.items():
        a, d9, d10 = (t.loc[(model, v)] for v in ("all", "2022-09-09", "2022-09-10"))
        want = (f"| {name} | {a.pr_auc:.3f} ({a.pr_auc_low:.3f}-{a.pr_auc_high:.3f}) | {d9.pr_auc:.3f} | {d10.pr_auc:.3f} "
                f"| {a.precision_100:.3f} | {a.f1:.3f} |")
        assert want in README, want


def test_the_other_quoted_numbers_match():
    t = pd.read_csv(RES / "compare_test.csv").set_index(["model", "view"])
    under_way = t.loc[("GNN", "continuing")]
    assert round(under_way.recall_100 * under_way.positives) == 160 and "About 160 of the GNN's 197" in README
    assert t.loc[("GNN", "all")].hits_100 == 197
    assert all(t.loc[(m, "unlisted")].recall_100 == 0 and t.loc[(m, "unlisted")].positives == 648 for m in NAMES.values())
    s = pd.read_csv(RES / "investigator_rescored_summary.csv").set_index("run").loc["held-out"]
    assert f"**{s.corrected_passed} of {s.questions}** held-out" in README and s.published_passed == 17


def test_the_readme_links_exist():
    import re
    for link in re.findall(r"\]\((?!http)([^)#]+)\)", README):
        assert (ROOT / link).exists(), link
