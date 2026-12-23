"""Numbers and verdicts in docs/release3_setup.md equal the saved files, and the drop rules are applied as written."""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "docs" / "results"
sys.path.insert(0, str(ROOT / "src"))
DOC = (ROOT / "docs" / "release3_setup.md").read_text(encoding="utf-8")
read = lambda name: pd.read_csv(RES / f"release3_{name}.csv")
row = lambda *cells: "| " + " | ".join(cells) + " |"


def test_the_ceiling_numbers():
    m, s, u, g = read("ceiling_matched"), read("ceiling_shuffles"), read("ceiling_usable"), read("ceiling_groups")
    a = m[m["group"] == "unnamed"]
    assert row("Missed, no named pattern", *(f"{r.roc_auc:.3f} ({r.low:.3f}-{r.high:.3f})" for r in a.itertuples())) in DOC
    assert set(a["verdict"]) == {"a usable difference"} and (a["low"] > 0.65).all()
    assert row("Control: named pattern", *(f"{x:.3f}" for x in m[m["group"] == "named"]["roc_auc"])) in DOC
    assert len(s) == 20 and row("Control: labels shuffled, average of 20", *(f"{x:.3f}" for x in s.drop(columns="shuffle").mean())) in DOC
    f = u["found_by_the_special_model"]
    assert "finds {:.0%}, {:.0%} and {:.0%} of the missed accounts".format(*f) in DOC
    assert "PR-AUC would be {:.3f}, {:.3f} and {:.3f}".format(*g["pr_auc_if_named_rings_were_perfect"]) in DOC


def test_the_case_numbers_and_the_drop_rule():
    t = read("cases")
    p = t[t["model"] == "partner tree"].groupby("day").mean(numeric_only=True)
    for name, column, form in (("Cases", "cases", "{:,.0f}"), ("Largest case, accounts", "largest", "{:.0f}"), ("Right, alerts in a group", "precision_grouped", "{:.0%}"),
                               ("Right, lone alerts", "precision_lone", "{:.0%}"), ("Work saved by leaving lone alerts out", "work_saved_without_lone", "{:.0%}"),
                               ("Right alerts kept when lone ones are left out", "right_kept_without_lone", "{:.0%}"),
                               ("... when as many lowest scores are left out instead", "right_kept_without_lowest", "{:.0%}")):
        assert row(name, *(form.format(x) for x in p[column])) in DOC, name
    biggest = t.groupby("model")["largest"].max()
    assert biggest["partner tree"] < 100 < min(biggest["GNN"], biggest["average"])
    assert f"The largest case in any run has {biggest['partner tree']} accounts" in DOC and f"reach {biggest['GNN']} and {biggest['average']} accounts" in DOC
    assert (p["right_kept_without_lone"] > p["right_kept_without_lowest"]).all()


def test_the_average_is_kept_and_the_second_look_dropped_by_the_written_rules():
    r, d, big = read("blend_ranges"), read("blend_differences"), read("blend_big_accounts")
    table = r.pivot(index="model", columns="day", values="pr_auc")
    days = ["2022-09-09", "2022-09-10", "2022-09-11", "all days"]
    for name, model in (("Partner tree", "partner tree, 3 seeds averaged"), ("GNN", "GNN, 3 seeds averaged"), ("**Average of both**", "average"),
                        ("Partner tree + second look", "partner tree + second look"), ("Average + second look", "average + second look")):
        assert row(name, *(f"{table.loc[model, x]:.3f}" for x in days)) in DOC, name
    of = lambda pair: d[d["pair"] == pair].set_index("day")
    kept = of("average minus GNN, 3 seeds averaged")
    a = kept.loc["all days"]
    assert a["low"] > 0 and (kept.drop("all days")["difference"] > 0).all()
    assert f"{a.difference:+.3f} ({a.low:+.3f} to {a.high:+.3f})**, 3 of 3 days" in DOC
    n = big.pivot(index="day", columns="model", values="wrong_next_to_a_big_account")
    assert (n["average + second look"] > n["average"]).sum() == 2  # the drop rule: more false alerts there on 2 or more days
    look = of("average + second look minus average").loc["all days"]
    assert f"{look.difference:+.3f} ({look.low:+.3f} to {look.high:+.3f})**, all of it on Friday" in DOC
