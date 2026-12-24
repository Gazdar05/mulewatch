"""HI-Medium loading (src/mulewatch/sealed.py) on a small made-up file: sealing, dates, and agreement with folds.py."""

import numpy as np
import pandas as pd
import pytest

from mulewatch import db, features, folds, graph, partners, sealed

HEADER = "Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,Amount Paid,Payment Currency,Payment Format,Is Laundering"
PLAN = sealed.Plan(("2022-09-03", "2022-09-04"), ("2022-09-05", "2022-09-05"), ("2022-09-06", "2022-09-07"))


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("raw")
    rng = np.random.default_rng(0)
    lines, listed = [], []
    for i in range(3000):
        day, a, b = int(rng.integers(1, 10)), int(rng.integers(0, 60)), int(rng.integers(0, 60))
        euro = rng.random() < 0.3
        paid = round(float(rng.integers(10, 9000)) + 0.5, 2)
        got = round(paid * 1.25, 2) if euro else paid
        bad = int(rng.random() < 0.05 or day > 7)
        line = (f"2022/09/{day:02d} {rng.integers(0, 24):02d}:{rng.integers(0, 60):02d},0{a % 5},A{a},0{b % 5},A{b},{got:.2f},US Dollar,"
                f"{paid:.2f},{'Euro' if euro else 'US Dollar'},{rng.choice(['ACH', 'Cheque', 'Wire'])},{bad}")
        lines.append(line)
        if bad and i % 2:
            listed.append(line)
    (d / "t.csv").write_text("\n".join([HEADER, *lines]) + "\n", encoding="utf-8")
    (d / "p.txt").write_text("\n".join(["BEGIN LAUNDERING ATTEMPT - FAN-OUT", *listed, "END LAUNDERING ATTEMPT - FAN-OUT"]) + "\n", encoding="utf-8")
    return d


@pytest.fixture(scope="module")
def loaded(files, tmp_path_factory):
    con = db.connect(":memory:")
    counts = sealed.load(con, files / "t.csv", files / "p.txt", PLAN)
    const = sealed.learn_constants(con, PLAN)
    out = tmp_path_factory.mktemp("out")
    for day in PLAN.days("learn") + PLAN.days("setup"):
        sealed.build_day(con, day, PLAN, out)
    return con, counts, const, out


def read(out, what, day):
    return db.connect(":memory:").execute(f"SELECT * FROM read_parquet('{(out / f'{what}_{day}.parquet').as_posix()}')").df()


def test_no_test_label_is_in_the_database_and_later_rows_are_only_counted(files, loaded):
    con, counts, _, _ = loaded
    raw = pd.read_csv(files / "t.csv")
    days = pd.to_datetime(raw["Timestamp"])
    assert counts["transfers"] == 3000 and counts["laundering"] == raw["Is Laundering"].sum()
    assert counts["transfers_after_end"] == (days >= "2022-09-08").sum()
    assert con.execute("SELECT max(ts) FROM transactions").fetchone()[0] < pd.Timestamp("2022-09-08")
    assert con.execute("SELECT count(is_laundering) FROM transactions WHERE ts >= '2022-09-06'").fetchone()[0] == 0
    assert con.execute("SELECT count(is_laundering) FROM transactions").fetchone()[0] == (days < "2022-09-06").sum()


def test_a_sealed_row_never_gets_a_tag_not_even_for_a_moment(files, monkeypatch):
    """The label table used to say UNLISTED on every sealed row until an update cleared it: 90 million rows on HI-Large."""
    con, ran = db.connect(":memory:"), []
    real = db.run

    def run(c, name, **k):
        out = real(c, name, **k)
        if name == "labels_transactions":
            ran.append(c.execute("SELECT count(*) FROM transaction_labels WHERE label IS NULL AND typology IS NOT NULL").fetchall()[0][0])
        return out

    monkeypatch.setattr(db, "run", run)
    sealed.load(con, files / "t.csv", files / "p.txt", PLAN)
    assert ran == [0] and con.execute("SELECT count(*) FROM transaction_labels WHERE label IS NULL").fetchone()[0] > 0


def test_a_leaked_label_is_caught(files):
    con = db.connect(":memory:")
    sealed.load(con, files / "t.csv", files / "p.txt", PLAN)
    con.execute("UPDATE transactions SET is_laundering = 0 WHERE row_id = (SELECT max(row_id) FROM transactions WHERE ts >= '2022-09-06')")
    with pytest.raises(sealed.Sealed):
        sealed.check_sealed(con, PLAN)


def test_a_test_day_needs_a_logged_opening(tmp_path, loaded):
    con, _, _, out = loaded
    with pytest.raises(sealed.Sealed):
        sealed.build_day(con, "2022-09-06", PLAN, out)
    log = tmp_path / "log.md"
    log.write_text("# Opening log\n\nNothing opened yet.\n", encoding="utf-8")
    plan = sealed.Plan(PLAN.learn, PLAN.setup, PLAN.test, opening_log=str(log))
    with pytest.raises(sealed.Sealed):
        plan.check("2022-09-06")
    log.write_text("# Opening log\n\n- 2022-01-01 | approved\n", encoding="utf-8")
    assert plan.check("2022-09-06") == pd.Timestamp("2022-09-06")
    with pytest.raises(sealed.Sealed):
        plan.check("2022-09-08")
    with pytest.raises(sealed.Sealed):
        sealed.HI_MEDIUM.check("2022-09-12")


def test_a_test_day_closes_again_once_its_result_exists(tmp_path):
    log, result = tmp_path / "log.md", tmp_path / "result.csv"
    log.write_text("- 2022-01-01 | approved\n", encoding="utf-8")
    plan = sealed.Plan(PLAN.learn, PLAN.setup, PLAN.test, opening_log=str(log), result=str(result))
    assert plan.check("2022-09-06") == pd.Timestamp("2022-09-06")
    result.write_text("x\n", encoding="utf-8")
    with pytest.raises(sealed.Sealed, match="closed"):
        plan.check("2022-09-06")
    assert plan.check("2022-09-05") == pd.Timestamp("2022-09-05")
    assert sealed.HI_MEDIUM.result.endswith("hi_medium_test_runs.csv") and sealed.HI_LARGE.result.endswith("hi_large_test_runs.csv")


def test_changing_every_later_transfer_changes_no_row_of_a_day(files, loaded, tmp_path):
    _, _, _, out = loaded
    text = (files / "t.csv").read_text(encoding="utf-8").splitlines()
    kept = [text[0]] + [s if s < "2022/09/05" else s.replace("ACH", "Wire").replace(",0\r", ",1") for s in text[1:]]
    kept += ["2022/09/05 00:00,01,A1,02,A2,5.00,US Dollar,5.00,US Dollar,ACH,1"] * 50
    (tmp_path / "t.csv").write_text("\n".join(kept) + "\n", encoding="utf-8")
    con = db.connect(":memory:")
    sealed.load(con, tmp_path / "t.csv", files / "p.txt", PLAN)
    sealed.learn_constants(con, PLAN)
    sealed.build_day(con, "2022-09-04", PLAN, tmp_path)
    pd.testing.assert_frame_equal(read(tmp_path, "rows", "2022-09-04"), read(out, "rows", "2022-09-04"))


def test_partner_columns_and_labels_agree_with_the_existing_code(files, loaded):
    con, _, const, out = loaded
    day = pd.Timestamp("2022-09-05")
    rows = read(out, "rows", "2022-09-05")
    edges = pd.concat([read(out, "edges", d) for d in ("2022-09-03", "2022-09-04", "2022-09-05")], ignore_index=True)
    want = partners.build(db.connect(":memory:"), graph.window_edges(edges, day), rows[["node_id", "day", *features.FEATURES]], day)
    got = rows[["node_id"]].merge(want, on="node_id", how="left")
    pd.testing.assert_frame_equal(rows[list(partners.COLUMNS)], got[list(partners.COLUMNS)], rtol=1e-12)
    raw = pd.read_csv(files / "t.csv", dtype=str)
    raw = raw[raw["Timestamp"].str.startswith("2022/09/05") & (raw["Is Laundering"] == "1")]
    keys = set(raw["From Bank"] + "|" + raw["Account"]) | set(raw["To Bank"] + "|" + raw["Account.1"])
    names = con.execute("SELECT node_id, account_key FROM accounts").df().set_index("node_id")["account_key"]
    truth = read(out, "truth", "2022-09-05")
    assert set(names[truth.loc[truth["label"] == 1, "node_id"]]) == keys and len(truth) == len(rows)
    assert const["hubs"] == sorted(folds.find_hubs(edges.assign(t=0), "2022-09-02")) == []
