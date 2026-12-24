"""scripts/ask.py from saved files to an answer, on the toy folder the container test uses."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("langgraph")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ask  # noqa: E402

from mulewatch import toy_root  # noqa: E402


def test_one_question_and_a_conversation(tmp_path):
    root = toy_root.build_release2(tmp_path / "root")
    out = []
    assert ask.main(["top", "3", "on", "Sep", "7"], root=root, show=out.append) == 0
    assert out[0].startswith("Top 3 by partner tree place on Sep 7") and "public synthetic benchmark" in out[0]
    out, questions = [], iter(["why is place 1 on Sep 7 flagged?", "top 3 on Sep 12", ""])
    assert ask.main([], root=root, read=lambda _: next(questions), show=out.append) == 0
    assert "What moves the partner tree's score most" in out[1] and "Sep 3-8 2022 only" in out[2]
