"""Day 12: the per-day graph (src/mulewatch/graph.py). Leakage tests T1-T9, worked out by hand.

The toy data has transfers at 23:59, 00:00 and 00:01 around midnight, so the cut-off at the end
of day D is tested at the minute. Tests that need torch are skipped where it is not installed (CI).
"""

import importlib.util

import duckdb
import numpy as np
import pandas as pd
import pytest

from mulewatch import features, graph, splits

HAS_TORCH = importlib.util.find_spec("torch") is not None
RATES = {"US Dollar": 1.0, "Euro": 2.0}
N = 6  # accounts 0..5; account 5 is a hub


def minute(day: int, hh: int, mm: int) -> int:
    """Minutes since Sep 1 00:00 for Sep <day> hh:mm."""
    return (day - 1) * 1440 + hh * 60 + mm


# Toy transfers: (row_id, ts, from, to, amount, currency, format, laundering flag)
TOY = [
    (1, "2022-09-02 23:59", 0, 1, 100.0, "US Dollar", "ACH", 0),     # before the 3-day window of Sep 5
    (2, "2022-09-03 00:00", 1, 2, 50.0, "Euro", "Cheque", 1),        # first minute of the window
    (3, "2022-09-04 12:00", 2, 2, 10.0, "US Dollar", "Cash", 0),     # self-transfer
    (4, "2022-09-05 23:59", 5, 3, 1000.0, "US Dollar", "Wire", 1),   # last minute of Sep 5 (hub sends)
    (5, "2022-09-06 00:00", 3, 4, 999.0, "US Dollar", "ACH", 1),     # first minute of Sep 6: FUTURE
    (6, "2022-09-06 00:01", 4, 0, 5.0, "US Dollar", "Bitcoin", 0),   # FUTURE
]
D5 = "2022-09-05"


def toy_con(flip: bool = False):
    con = duckdb.connect(":memory:")
    rows = [(r, pd.Timestamp(ts), f, t, a, c, fmt, (1 - flag) if flip else flag) for r, ts, f, t, a, c, fmt, flag in TOY]
    con.execute("CREATE TABLE transactions (row_id BIGINT, ts TIMESTAMP, from_bank VARCHAR, from_account VARCHAR,"
                " to_bank VARCHAR, to_account VARCHAR, amount_received DOUBLE, receiving_currency VARCHAR,"
                " amount_paid DOUBLE, payment_currency VARCHAR, payment_format VARCHAR, is_laundering TINYINT)")
    con.execute("CREATE TABLE transaction_labels (row_id BIGINT, ts TIMESTAMP, from_node BIGINT, to_node BIGINT,"
                " label TINYINT, typology VARCHAR)")
    for r, ts, f, t, a, c, fmt, flag in rows:
        con.execute("INSERT INTO transactions VALUES (?, ?, 'b', ?, 'b', ?, ?, ?, ?, ?, ?, ?)",
                    [r, ts, str(f), str(t), a, c, a, c, fmt, flag])
        con.execute("INSERT INTO transaction_labels VALUES (?, ?, ?, ?, ?, ?)",
                    [r, ts, f, t, flag, "CYCLE" if flag else None])
    return con


def toy_edges(flip: bool = False) -> pd.DataFrame:
    return graph.edge_frame(toy_con(flip), pd.DataFrame({"row_id": [r[0] for r in TOY]}), RATES)


def toy_rows(day: str = D5, value: float = 1.0) -> pd.DataFrame:
    """Feature rows of accounts 1, 3 and 5 on `day` (all columns = value; one empty)."""
    rows = pd.DataFrame({c: [value] * 3 for c in features.FEATURES})
    rows["max_usd_ach"] = [np.nan, value, value]
    rows.insert(0, "day", pd.Timestamp(day))
    rows.insert(0, "node_id", [1, 3, 5])
    return rows


def toy_transforms():
    rows = toy_rows("2022-09-04").assign(**{c: [1.0, 2.0, 3.0] for c in features.FEATURES})
    return graph.fit_transforms(rows)


def build(edges=None, rows=None, seeds=None, day=D5, window=3):
    edges = toy_edges() if edges is None else edges
    rows = toy_rows(day) if rows is None else rows
    seeds = pd.DataFrame({"node_id": [1, 3], "day": pd.Timestamp(day), "label": [0, 1]}) if seeds is None else seeds
    return graph.day_arrays(edges, rows, toy_transforms(), day, seeds, n_nodes=N, window=window)


# ---------------------------------------------------------------- edges

def test_edge_frame_columns_and_values():
    e = toy_edges().set_index("row_id")
    assert list(toy_edges().columns) == list(graph.EDGE_COLUMNS)
    assert e.loc[2, "t"] == minute(3, 0, 0)
    assert e.loc[2, "usd"] == 100.0          # 50 Euro at the toy rate 2.0
    assert e.loc[3, "self_transfer"] == 1 and e.loc[2, "self_transfer"] == 0


def test_edge_sql_never_selects_the_laundering_flag():
    import re
    code = "\n".join(line.split("--")[0] for line in graph.db.read_sql("graph_edges").lower().splitlines())
    assert "is_laundering" not in code and "typology" not in code
    assert re.search(r"\blabel\b", code) is None        # transaction_labels is read for node ids only


def test_unknown_currency_refused():
    with pytest.raises(Exception, match="no TRAIN rate"):
        graph.edge_frame(toy_con(), pd.DataFrame({"row_id": [2]}), {"US Dollar": 1.0})


# ---------------------------------------------------------------- T1, T2, T4: the cut-off and the window

def test_t1_no_edge_after_the_end_of_the_day():
    a = build()
    assert a["edge_time"].max() < minute(6, 0, 0)
    assert minute(5, 23, 59) in a["edge_time"]          # last minute of D is in
    assert minute(6, 0, 0) not in a["edge_time"]        # 00:00 on D+1 belongs to D+1


def test_t2_deleting_the_future_changes_nothing():
    full = build()
    past = build(edges=toy_edges().query(f"t < {minute(6, 0, 0)}"))
    for key in ("x", "edge_index", "edge_attr", "edge_time", "seed_index", "y"):
        assert np.array_equal(full[key], past[key]), key


def test_t4_window_starts_at_midnight_of_d_minus_2():
    a = build()
    assert sorted(a["edge_time"].tolist()) == [minute(3, 0, 0), minute(4, 12, 0), minute(5, 23, 59)]
    assert minute(2, 23, 59) not in a["edge_time"]


def test_window_of_five_days_reaches_sep_1():
    a = build(window=5)
    assert minute(2, 23, 59) in a["edge_time"]


def test_edge_features_by_hand():
    a = build()
    order = np.argsort(a["edge_time"])
    attr = a["edge_attr"][order]
    assert list(graph.EDGE_FEATURES) == ["log_usd"] + [f"format_{f}" for f in graph.FORMATS] + ["self_transfer", "age_days"]
    # row 2: 100 dollars, Cheque, not self, made 2 days before Sep 5
    cheque = graph.EDGE_FEATURES.index("format_Cheque")
    assert attr[0, 0] == pytest.approx(np.log1p(100.0))
    assert attr[0, cheque] == 1 and attr[0, 1:8].sum() == 1
    assert attr[0, -2] == 0 and attr[0, -1] == 2
    assert attr[1, -2] == 1 and attr[1, -1] == 1        # row 3: self-transfer on Sep 4
    assert attr[2, -1] == 0                             # row 4: today
    assert a["edge_index"][:, order][:, 2].tolist() == [5, 3]


# ---------------------------------------------------------------- nodes and transforms

def test_node_inputs_are_features_flags_and_active():
    assert list(graph.NODE_INPUTS) == list(features.FEATURES) + [f"{c}_empty" for c in graph.EMPTY_COLUMNS] + ["active_today"]
    a = build()
    assert a["x"].shape == (N, len(graph.NODE_INPUTS))
    active = a["x"][:, -1]
    assert active.tolist() == [0, 1, 0, 1, 0, 1]
    assert not a["x"][[0, 2, 4]].any()                  # inactive accounts are all zeros


def test_empty_value_becomes_zero_with_a_flag():
    a = build()
    col = graph.NODE_INPUTS.index("max_usd_ach")
    flag = graph.NODE_INPUTS.index("max_usd_ach_empty")
    assert a["x"][1, col] == 0 and a["x"][1, flag] == 1
    assert a["x"][3, flag] == 0


def test_transform_by_hand():
    t = toy_transforms()
    # count column: values 1, 2, 3 -> log1p -> mean and population sd
    logs = np.log1p([1.0, 2.0, 3.0])
    assert t["mean"]["out_count"] == pytest.approx(logs.mean())
    assert t["std"]["out_count"] == pytest.approx(logs.std())
    # share column: not logged
    assert t["mean"]["ach_share"] == pytest.approx(2.0)


def test_unexpected_empty_column_refused():
    rows = toy_rows()
    rows.loc[0, "out_count"] = np.nan
    with pytest.raises(ValueError, match="empty"):
        build(rows=rows)


# ---------------------------------------------------------------- T5, T6: allowed inputs, labels never inputs

def test_t5_other_columns_never_reach_x():
    rows = toy_rows()
    plain = build(rows=rows)["x"]
    noisy = build(rows=rows.assign(is_hub=[0, 0, 1], label=[1, 0, 1], typology="CYCLE", bank="b"))["x"]
    assert np.array_equal(plain, noisy)


def test_t5_rows_without_every_feature_refused():
    with pytest.raises(ValueError):
        build(rows=toy_rows().drop(columns="ach_share"))


def test_t6_labels_and_laundering_flag_never_inputs():
    a = build()
    b = build(edges=toy_edges(flip=True),
              seeds=pd.DataFrame({"node_id": [1, 3], "day": pd.Timestamp(D5), "label": [1, 0]}))
    for key in ("x", "edge_index", "edge_attr", "edge_time", "seed_index"):
        assert np.array_equal(a[key], b[key]), key
    assert a["y"].tolist() == [0, 1] and b["y"].tolist() == [1, 0]
    assert toy_edges().equals(toy_edges(flip=True))


# ---------------------------------------------------------------- T7, T8, T9

def test_t7_scaling_refuses_rows_outside_train():
    rows = toy_rows("2022-09-07")
    with pytest.raises(ValueError, match="TRAIN"):
        graph.fit_transforms(rows)


def test_t8_seeds_are_the_tree_learning_rows():
    feats = pd.concat([toy_rows("2022-09-02"), toy_rows(D5)], ignore_index=True)
    truth = feats[["node_id", "day"]].assign(label=0, is_hub=lambda f: f["node_id"] == 5)
    s = graph.seed_rows(feats, truth, D5)
    assert s["node_id"].tolist() == [1, 3]               # hub 5 and Sep 2 rows are not seeds
    assert list(s.columns) == ["node_id", "day", "label"]


def test_seeds_must_be_on_the_scored_day():
    with pytest.raises(ValueError, match="day"):
        build(seeds=pd.DataFrame({"node_id": [1], "day": pd.Timestamp("2022-09-04"), "label": [0]}))


def test_t9_locked_parts_refused_before_anything_is_read():
    for part in splits.LOCKED_PARTS:
        with pytest.raises(splits.TestLocked):
            graph.part_edges(None, part, RATES)


# ---------------------------------------------------------------- T3: message passing (torch)

@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed (CI)")
def test_t3_message_passing_ignores_the_future():
    import torch
    from torch_geometric.nn import GINEConv

    torch.manual_seed(0)
    width = len(graph.NODE_INPUTS)
    conv1 = GINEConv(torch.nn.Linear(width, width), edge_dim=len(graph.EDGE_FEATURES))
    conv2 = GINEConv(torch.nn.Linear(width, width), edge_dim=len(graph.EDGE_FEATURES))

    def out(arrays):
        d = graph.to_data(arrays)
        h = torch.relu(conv1(d.x, d.edge_index, d.edge_attr))
        return conv2(h, d.edge_index, d.edge_attr)[d.seed_index].detach().numpy()

    base = out(build())
    extra = pd.DataFrame({"row_id": [7], "src": [0], "dst": [3], "t": [minute(6, 0, 0)], "usd": [1e6],
                          "payment_format": ["ACH"], "self_transfer": [0]})
    future_rows = toy_rows("2022-09-06", value=99.0)
    changed = out(build(edges=pd.concat([toy_edges(), extra], ignore_index=True),
                        rows=pd.concat([toy_rows(), future_rows], ignore_index=True)))
    assert np.array_equal(base, changed)
