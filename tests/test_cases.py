"""Alerts grouped into cases: hubs never link, nothing later than the day counts, and no label is read."""

import numpy as np
import pandas as pd
import pytest

from mulewatch import cases

DAY = 10 * 1440  # minutes: day index 10 begins here


def edges(*rows):
    return pd.DataFrame(rows, columns=["src", "dst", "t"])


def scored(**s):
    return pd.DataFrame({"node_id": [int(k[1:]) for k in s], "score": list(s.values())})


def test_the_list_is_the_highest_scores_and_ties_have_a_fixed_order():
    s = scored(n5=1.0, n3=2.0, n9=1.0, n1=0.5)
    assert cases.alert_list(s, 2).tolist() == [3, 5]
    assert cases.alert_list(s.sample(frac=1, random_state=1), 2).tolist() == [3, 5]
    assert cases.alert_list(s, 99).tolist() == [3, 5, 9, 1]


def test_two_alerts_join_when_one_paid_the_other_in_the_window():
    e = edges((1, 2, DAY), (2, 3, DAY - 2 * 1440), (4, 5, DAY + 5))
    c = cases.group([1, 2, 3, 4, 6], e, day_index=10)
    assert c[1] == c[2] == c[3]
    assert c[4] not in (c[1], c[6]) and c[6] != c[1]  # 5 is not an alert, so 4 stays alone


def test_a_shared_partner_outside_the_list_does_not_join_two_alerts():
    c = cases.group([1, 2], edges((1, 7, DAY), (7, 2, DAY)), day_index=10)
    assert c[1] != c[2]


def test_a_hub_never_links_and_stays_alone():
    c = cases.group([1, 2, 3], edges((1, 2, DAY), (2, 3, DAY)), day_index=10, hubs={2})
    assert len({c[1], c[2], c[3]}) == 3


def test_transfers_before_the_window_or_after_the_day_change_nothing():
    e = edges((1, 2, DAY + 1440), (1, 2, DAY - 2 * 1440 - 1))
    c = cases.group([1, 2], e, day_index=10)
    assert c[1] != c[2]


def test_a_transfer_to_oneself_is_no_link_and_an_empty_day_works():
    assert cases.group([1], edges((1, 1, DAY)), day_index=10).tolist() == [0]
    assert len(cases.group([], edges((1, 2, DAY)), day_index=10)) == 0


def test_labels_are_refused_not_ignored():
    with pytest.raises(ValueError, match="label"):
        cases.group([1], edges((1, 2, DAY)).assign(label=1), day_index=10)
    with pytest.raises(ValueError, match="label"):
        cases.alert_list(scored(n1=1.0).assign(label=1), 1)


def test_the_measures_on_a_day_counted_by_hand():
    # 1-2-3 one case (right, right, wrong), 4 and 5 alone (right, wrong)
    s = scored(n1=9.0, n2=2.0, n3=8.0, n4=1.0, n5=7.0, n6=0.0)
    truth = pd.DataFrame({"node_id": [1, 2, 3, 4, 5, 6], "label": [1, 1, 0, 1, 0, 1]})
    links = pd.DataFrame({"from_node": [1, 4], "to_node": [2, 6], "attempt_id": [70, 71]})
    e = edges((1, 2, DAY), (2, 3, DAY))
    m = cases.measure(s, truth, links, e, day_index=10, k=5)
    assert (m["alerts"], m["cases"], m["lone"], m["largest"]) == (5, 3, 2, 3)
    assert m["precision_grouped"] == pytest.approx(2 / 3) and m["precision_lone"] == pytest.approx(1 / 2)
    assert (m["rings_active"], m["rings_found"], m["rings_found_grouped"]) == (2, 2, 1)
    assert m["right_kept_without_lone"] == pytest.approx(2 / 3)
    # the fair rival: leave out the 2 LOWEST scores (4 and 2) instead of the 2 lone alerts
    assert m["right_kept_without_lowest"] == pytest.approx(1 / 3)
    assert m["work_saved_without_lone"] == pytest.approx(2 / 5)


def test_labels_can_not_change_the_cases():
    rng = np.random.default_rng(0)
    n = 300
    s = pd.DataFrame({"node_id": np.arange(n), "score": rng.normal(size=n)})
    e = pd.DataFrame({"src": rng.integers(0, n, 400), "dst": rng.integers(0, n, 400), "t": DAY + rng.integers(0, 1440, 400)})
    links = pd.DataFrame({"from_node": [0], "to_node": [1], "attempt_id": [1]})
    one, two = (cases.measure(s, pd.DataFrame({"node_id": np.arange(n), "label": y}), links, e, day_index=10, k=100)
                for y in (np.zeros(n, int), np.ones(n, int)))
    assert [one[c] for c in ("alerts", "cases", "lone", "largest")] == [two[c] for c in ("alerts", "cases", "lone", "largest")]
