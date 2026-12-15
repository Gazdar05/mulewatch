import math

import pytest

pytest.importorskip("matplotlib")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from mulewatch import viz  # noqa: E402


def test_human_formatter():
    assert [viz.human(x) for x in (42, 1500, 207382, 1114921, 2e9)] == ["42", "1.5K", "207K", "1.11M", "2B"]


def test_layout_fan_out_and_fan_in():
    out = viz.layout_nodes([("S", "A"), ("S", "B"), ("S", "C")])
    assert out["S"] == (0.0, 0.0) and {out[k][0] for k in "ABC"} == {1.0}
    assert sorted(out[k][1] for k in "ABC") == [-1.0, 0.0, 1.0]
    fan_in = viz.layout_nodes([("A", "R"), ("B", "R")])
    assert fan_in["R"] == (1.0, 0.0) and fan_in["A"][0] == 0.0


def test_layout_cycle_is_on_unit_circle():
    out = viz.layout_nodes([("A", "B"), ("B", "C"), ("C", "A")])
    assert len(out) == 3
    assert all(math.isclose(math.hypot(x, y), 1.0) for x, y in out.values())


def test_draw_pattern_runs_and_labels_every_node_and_edge():
    rows = [["2022/09/01 00:0%d" % i, "01", "S", "02", r, "1", "Euro", "1", "Euro", "ACH", "1"]
            for i, r in enumerate("ABC")]
    fig, ax = plt.subplots()
    viz.draw_pattern(ax, rows, "FAN-OUT example")
    texts = {t.get_text() for t in ax.texts}
    assert {"A", "B", "C", "D"} <= texts and {"1", "2", "3"} <= texts   # 4 nodes, 3 edges
    plt.close(fig)
