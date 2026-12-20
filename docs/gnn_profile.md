# GNN time and memory (Day 17)

Approved by Zayyan in the block plan of 2026-12-19. Code: `scripts/profile_gnn.py`. Tests: `tests/test_profile_gnn.py`. Saved numbers: `docs/results/gnn_profile.csv`.

## What is measured, and how

- **The model:** the setting frozen on Day 15 (`docs/gnn_manifest.json`), in mixed precision.
- **The two paths:** sampled (the main path, at most 25 transfers per direction per step) and full batch (the whole 3-day graph at once).
- **The days:** Sep 3-6, TRAIN only. No quality number is computed here, and no validation, test or stress row is read.
- **Training time:** 4 rounds (epochs) over the four days. The first one includes warm-up (the GPU prepares its work), so it is shown on its own; the usual time is the middle value of the other three.
- **Scoring time:** one day, scored 3 times; the middle value is kept.
- **Memory:** the most GPU memory PyTorch held at any moment. A run **fits** only if it finishes at or below 6,500 MiB, because the desktop uses part of the 8 GB card and Windows spills the rest into slow system memory (`docs/gnn_memory.md`).
- **The guard:** the script refuses to start when the GPU is not free (`gpu_guard.check_now`).

## Results (`docs/results/gnn_profile.csv`, RTX 5060 Laptop, one run)

| Path | Training, one round over Sep 3-6 | Peak memory, training | Scoring one day | Peak memory, scoring | Fits |
|---|---|---|---|---|---|
| sampled (main) | 19.1 s | 294 MiB | 2.6-3.5 s | 122-188 MiB | yes |
| full batch | 1.5 s (first round 2.1 s) | 5,019 MiB | 0.20-0.25 s | 1,362-2,516 MiB | yes |

- Both paths fit below 6,500 MiB. Full-batch training is about 12 times faster per round but uses about 17 times the memory and is close enough to the line that other programs on the card could push it over.
- A round is not the same amount of learning on the two paths: full batch makes one update per day, sampled one per 2,048 accounts. So these times say nothing about which path learns faster. Day 14 chose sampled by its score.
- These are single measurements on a laptop. Other runs in this project varied by much more than one might expect (one Day 16 run took over 14,000 s).

### Planted bugs (8 of 8 caught, `tests/test_profile_gnn.py`)
Warm-up hidden in the usual time; one round accepted; a peak above the line counted as a fit; an unfinished run counted as a fit; transfers counted once per direction; the path label wrong; the GPU guard skipped; validation edges read.
