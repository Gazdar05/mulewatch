"""Write a toy folder in the layout the service reads (src/mulewatch/toy_root.py): random numbers only.

    python scripts/make_toy_root.py OUT_FOLDER

OUT_FOLDER must be empty or not exist. Used by CI and the container smoke test (Day 22).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mulewatch import toy_root  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print("toy folder written:", toy_root.build(sys.argv[1]))
