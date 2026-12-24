"""sealed.blind_copy: a database without any label and without any later transfer must give the same model inputs."""

import pandas as pd
import pytest

from mulewatch import db, sealed
from test_hi_large_plan import build, files  # noqa: F401
from test_sealed import PLAN


def table(folder, what, day):
    return db.connect(":memory:").execute(f"SELECT * FROM read_parquet('{(folder / f'{what}_{day}.parquet').as_posix()}')").df()


@pytest.mark.parametrize("day", ["2022-09-04", "2022-09-05"])
def test_no_label_and_no_later_transfer_changes_an_input(files, tmp_path, day):  # noqa: F811
    con, saved = build(files, PLAN, tmp_path / "a", day)
    blind = sealed.blind_copy(con, day, tmp_path / "copy")
    assert blind.execute("SELECT count(is_laundering), max(ts) < TIMESTAMP '2022-09-06' FROM transactions").fetchall()[0] == (0, True)
    assert blind.execute("SELECT count(label) + count(typology) FROM transaction_labels").fetchall()[0][0] == 0
    sealed.build_day(blind, day, PLAN, tmp_path / "b")
    for what in ("rows", "edges"):
        pd.testing.assert_frame_equal(saved[what], table(tmp_path / "b", what, day), check_exact=True)
    assert saved["truth"]["label"].notna().all() and table(tmp_path / "b", "truth", day)["label"].isna().all()


def test_the_check_sees_a_column_that_uses_a_label(files, tmp_path, monkeypatch):  # noqa: F811
    """A planted leak: out_count goes up by one for accounts in laundering. The comparison must notice it."""
    real = db.read_sql

    def planted(name):
        sql = real(name)
        if name != "features_account_day":
            return sql
        return ("SELECT x.* REPLACE (x.out_count + coalesce(l.bad, 0) AS out_count) FROM (" + sql.rstrip().rstrip(";") + ") x LEFT JOIN "
                "(SELECT from_node AS node_id, max(label) AS bad FROM transaction_labels GROUP BY 1) l USING (node_id)")

    monkeypatch.setattr(db, "read_sql", planted)
    con, saved = build(files, PLAN, tmp_path / "a", "2022-09-05")
    sealed.build_day(sealed.blind_copy(con, "2022-09-05", tmp_path / "copy"), "2022-09-05", PLAN, tmp_path / "b")
    assert not saved["rows"].equals(table(tmp_path / "b", "rows", "2022-09-05"))
