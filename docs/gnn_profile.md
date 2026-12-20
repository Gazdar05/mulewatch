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
