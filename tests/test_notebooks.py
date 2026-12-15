"""Hygiene checks for committed notebooks (no nbformat needed: a notebook is just JSON)."""

import json
import re
from pathlib import Path

import pytest

NOTEBOOKS = sorted((Path(__file__).resolve().parents[1] / "notebooks").glob("*.ipynb"))


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_is_executed_small_and_clean(path):
    raw = path.read_text(encoding="utf-8")
    nb = json.loads(raw)
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code and all(c["execution_count"] is not None for c in code), "run Restart and Run All first"
    outputs = [o for c in code for o in c["outputs"]]
    assert not [o for o in outputs if o["output_type"] == "error"], "a cell raised an error"
    assert len(raw.encode()) < 2_000_000, "notebook with outputs should stay under about 2 MB"
    assert not re.search(r"[A-Za-z]:\\\\|/Users/|AppData|KGAT_[0-9a-f]{8}", raw), "path or token-like string in notebook"
