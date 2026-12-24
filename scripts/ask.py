"""Ask the investigator (v2) about the saved alerts of Sep 3-8, 2022. This computer only; no GPU and no language model needed.

  python scripts/ask.py "Why is the account at place 2 on Sep 7 flagged?"
  python scripts/ask.py                 asks for questions until you press Enter on an empty line
Plain keyword rules turn the question into a request; code writes every number. Start-up checks all saved files (about 20 s).
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mulewatch import service as sv  # noqa: E402
from mulewatch.investigator import tools as tl, v2  # noqa: E402


def main(words: list[str], root: Path = ROOT, read=input, show=print) -> int:
    store = sv.load("2", root)
    inv = v2.InvestigatorV2(tl.Tools(sv.create_app(store), store.columns, store.release))
    if words:
        show(inv.ask(" ".join(words))["text"])
        return 0
    show('Ask about Sep 3-8, for example "top 5 on Sep 7" or "money sent by place 3 on Sep 8". Empty line: stop.')
    while (question := read("> ").strip()):
        show(inv.ask(question)["text"] + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
