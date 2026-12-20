"""Day 17: how long the chosen GNN takes and how much GPU memory it needs. Rules: docs/gnn_profile.md.

  .venv/Scripts/python scripts/profile_gnn.py

Both paths (sampled, full batch) with the setting frozen in docs/gnn_manifest.json, on the TRAIN days
Sep 3-6 only: seconds per training epoch, seconds to score one day, peak GPU memory. No quality number is
computed and no validation, test or stress row is read. A path that does not fit is written down as such.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import train_gnn as tg  # noqa: E402
from mulewatch import gnn, sampling  # noqa: E402

MANIFEST = ROOT / "docs" / "gnn_manifest.json"
OUT = ROOT / "docs" / "results" / "gnn_profile.csv"
EPOCHS = 4  # the first one also warms the GPU up and is reported on its own
REPEATS = 3


# ---------------------------------------------------------------- pure parts

def epoch_seconds(start: float, stamps) -> dict:
    """First epoch (with warm-up) and the middle value of the others, from the time each epoch ended."""
    took = np.diff([start, *stamps])
    if len(took) < 2:
        raise ValueError("at least 2 epochs are needed: the first one is the warm-up")
    return {"first_epoch_seconds": round(float(took[0]), 2), "epoch_seconds": round(float(np.median(took[1:])), 2)}


def fits(peak_mib: float | None, line: float = tg.FIT_LINE_MIB) -> bool:
    """A run fits when it finished (a peak was measured) at or below the line of docs/gnn_memory.md."""
    return peak_mib is not None and bool(np.isfinite(peak_mib)) and peak_mib <= line


def row(path: str, what: str, day: str, peak: float | None, accounts: int, transfers: int, **times) -> dict:
    return {"path": path, "what": what, "day": day, "fits": fits(peak), "peak_mib": None if peak is None else round(peak),
            "accounts": accounts, "transfers": transfers,
            **{k: times.get(k) for k in ("first_epoch_seconds", "epoch_seconds", "score_seconds")}}


# ---------------------------------------------------------------- measuring

def n_transfers(g) -> int:
    """Transfers in the 3-day graph (each is stored once per direction; counted once here)."""
    return int(g.data[sampling.SENDS].edge_index.shape[1])


def profile_path(path: str, cfg: dict, graphs: dict) -> list[dict]:
    import torch

    cfg = gnn.with_settings(cfg, path=path)
    days = list(graphs.values())
    size = dict(accounts=sum(len(g.seed_index) for g in days), transfers=sum(n_transfers(g) for g in days))
    torch.cuda.empty_cache()
    stamps: list[float] = []
    start = time.perf_counter()
    try:
        fit = gnn.train(days, cfg, epochs=EPOCHS, device="cuda", log=lambda r: stamps.append(time.perf_counter()))
    except torch.OutOfMemoryError:
        print(f"{path}: training does not fit below {tg.FIT_LINE_MIB} MiB", flush=True)
        net = gnn.build_model(cfg).to("cuda")  # random weights: enough to time the scoring
        rows = [row(path, "train", "Sep 3-6", None, **size)]
    else:
        net = fit.model
        # the clock of train() starts after the model is built, so its own total is the fair start
        rows = [row(path, "train", "Sep 3-6", fit.peak_mib, **size, **epoch_seconds(stamps[-1] - fit.seconds, stamps))]
    for day, g in graphs.items():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        took = []
        try:
            for _ in range(REPEATS):
                start = time.perf_counter()
                gnn.score(net, g, cfg, device="cuda")
                took.append(time.perf_counter() - start)
            peak, seconds = torch.cuda.max_memory_allocated() / 2**20, round(float(np.median(took)), 2)
        except torch.OutOfMemoryError:
            peak, seconds = None, None
        rows.append(row(path, "score", day, peak, len(g.seed_index), n_transfers(g), score_seconds=seconds))
        print(rows[-1], flush=True)
    return rows


def main() -> int:
    import torch

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    start = time.perf_counter()
    graphs, checks = tg.load_graphs()
    build = round(time.perf_counter() - start, 1)
    free = tg.setup_gpu()  # refuses when the GPU is not free
    rows = [r for path in ("sampled", "full") for r in profile_path(path, manifest["config"], graphs)]
    out = pd.DataFrame(rows).assign(run=manifest["run_name"], gpu=torch.cuda.get_device_name(0), free_mib_at_start=free,
                                    load_four_days_seconds=build, git_commit=tg.git("rev-parse", "--short", "HEAD"),
                                    edges_sha256=checks["edges_sha256"][:16], written_on=str(date.today()))
    out.to_csv(OUT, index=False, lineterminator="\n")
    print(out.iloc[:, :10].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
