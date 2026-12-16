"""scripts/build_features.py must never be able to open the locked parts."""

from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_features.py"


def test_script_offers_no_way_to_open_the_test():
    text = SCRIPT.read_text(encoding="utf-8")
    assert "unlock_reason" not in text and "argparse" not in text and "sys.argv" not in text
