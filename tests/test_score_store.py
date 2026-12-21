"""The saved scores of the three frozen models for Sep 3-8 (Day 20, src/mulewatch/score_store.py).

Sep 3-6 are the days the models were fitted on, so their scores are IN-SAMPLE and never a result.
Sep 7-8 are validation. No other day may enter the store: the test and stress days stay closed.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

from mulewatch import model, score_store as ss

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs" / "score_store_manifest.json"


def toy(days=("2022-09-03", "2022-09-07"), shift=0.0):
    rows = [(n, pd.Timestamp(d)) for d in days for n in (1, 2, 3)]
    base = pd.DataFrame(rows, columns=["node_id", "day"])
    return {name: base.assign(score=[0.1 * (i + 1) + k + shift for i in range(len(base))])
            for k, name in enumerate(ss.MODELS)}


# ---------- which days, and how they are labelled

def test_sep_3_to_6_are_in_sample_and_sep_7_8_are_validation():
    assert [ss.sample_label(f"2022-09-0{d}") for d in range(3, 9)] == ["in-sample"] * 4 + ["validation"] * 2


@pytest.mark.parametrize("day", ["2022-09-01", "2022-09-02", "2022-09-09", "2022-09-10", "2022-09-11", "2022-09-18"])
def test_every_other_day_is_refused(day):
    with pytest.raises(ss.OutsideStore):
        ss.sample_label(day)


def test_assemble_labels_every_row():
    frame = ss.assemble(toy())
    assert list(frame.columns) == ss.COLUMNS
    assert set(frame.loc[frame.day == pd.Timestamp("2022-09-03"), "sample"]) == {"in-sample"}
    assert set(frame.loc[frame.day == pd.Timestamp("2022-09-07"), "sample"]) == {"validation"}


def test_assemble_refuses_a_test_day():
    with pytest.raises(ss.OutsideStore):
        ss.assemble(toy(days=("2022-09-07", "2022-09-09")))


def test_assemble_refuses_models_with_different_account_days():
    scores = toy()
    scores[ss.MODELS[1]] = scores[ss.MODELS[1]].iloc[1:]
    with pytest.raises(ValueError, match="same account-days"):
        ss.assemble(scores)


@pytest.mark.parametrize("col", ["label", "is_laundering", "typology", "is_positive"])
def test_assemble_refuses_anything_that_looks_like_a_label(col):
    scores = toy()
    scores[ss.MODELS[0]] = scores[ss.MODELS[0]].assign(**{col: 0})
    with pytest.raises(ValueError, match="label"):
        ss.assemble(scores)


def test_assemble_refuses_duplicate_account_days():
    scores = toy()
    scores = {n: pd.concat([s, s.iloc[:1]], ignore_index=True) for n, s in scores.items()}
    with pytest.raises(ValueError, match="duplicate"):
        ss.assemble(scores)


# ---------- checksums, saving and loading

def test_checksum_changes_when_one_score_changes_and_ignores_row_order():
    a = ss.assemble(toy())
    b = a.copy(); b.loc[0, ss.MODELS[2]] += 1e-9
    assert ss.checksum(a) != ss.checksum(b)
    assert ss.checksum(a) == ss.checksum(a.sample(frac=1, random_state=0))


def test_per_model_checksums_use_the_frozen_formula():
    scores = toy(days=("2022-09-07", "2022-09-08"))
    frame = ss.assemble(scores)
    for name in ss.MODELS:
        assert ss.model_checksums(frame, "validation")[name] == model.score_checksum(scores[name])


def test_save_and_load_round_trip(tmp_path):
    frame = ss.assemble(toy())
    man = ss.save(frame, tmp_path / "scores.parquet", tmp_path / "man.json", extra={"note": "toy"})
    got = ss.load(tmp_path / "scores.parquet", tmp_path / "man.json")
    assert ss.checksum(got) == man["checksum"] == ss.checksum(frame)
    assert man["rows_per_day"] == {"2022-09-03": 3, "2022-09-07": 3}
    assert man["in_sample_days"] == ["2022-09-03", "2022-09-04", "2022-09-05", "2022-09-06"]


def test_load_refuses_a_changed_file(tmp_path):
    frame = ss.assemble(toy())
    ss.save(frame, tmp_path / "scores.parquet", tmp_path / "man.json")
    ss.save(ss.assemble(toy(shift=1.0)), tmp_path / "other.parquet", tmp_path / "other.json")
    (tmp_path / "other.parquet").replace(tmp_path / "scores.parquet")
    with pytest.raises(ss.StoreMismatch):
        ss.load(tmp_path / "scores.parquet", tmp_path / "man.json")


# ---------- the validation read must be logged before it happens

def test_the_read_must_be_logged_first():
    head = "| # | Date | Stage | Read | Why | Changed anything? |\n|---|---|---|---|---|---|\n"
    assert not ss.read_is_logged(head + "| 30 | 2026-12-21 | Day 18 preparation, dry run | x | y | No |\n")
    assert ss.read_is_logged(head + "| 31 | 2026-12-21 | Day 20, saved scores | x | y | No |\n")


# ---------- the real store (local only: needs the saved files)

@pytest.mark.skipif(not MANIFEST.exists() or not (ROOT / ss.STORE_FILE).exists(), reason="needs the saved score store")
def test_the_real_store_reproduces_every_frozen_validation_checksum():
    frame = ss.load(ROOT / ss.STORE_FILE, MANIFEST)
    days = sorted(pd.to_datetime(frame.day).dt.strftime("%Y-%m-%d").unique())
    assert days == [f"2022-09-0{d}" for d in range(3, 9)]
    frozen = {name: json.loads((ROOT / path).read_text())["validation_score_checksum"] for name, path in ss.MANIFESTS.items()}
    assert ss.model_checksums(frame, "validation") == frozen
    assert not frame[list(ss.MODELS)].isna().any().any()
    assert (frame["sample"] == "in-sample").equals(frame["day"] <= pd.Timestamp("2022-09-06"))


@pytest.mark.skipif(not MANIFEST.exists(), reason="needs the score store manifest")
def test_the_manifest_says_in_sample_and_matches_the_models():
    man = json.loads(MANIFEST.read_text())
    assert "IN-SAMPLE" in man["warning"]
    for name, path in ss.MANIFESTS.items():
        assert man["model_sha256"][name] == json.loads((ROOT / path).read_text())["model_sha256"]
