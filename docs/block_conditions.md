# Conditions of the Days 13b to 18-prep block

Zayyan approved the block plan on 2026-12-19 and repeated these conditions on 2026-12-20. They are written here so that each rule is in the repo **before** the step it guards. A later number can't change any of them.

Three decision numbers of the plan (D1, D12, D19) have no text in this repo or in the plan file that could be read on 2026-12-20. Nothing below depends on them.

## Rules written before the step they guard

| Rule | What it says | Guards | Where it is enforced |
|---|---|---|---|
| D3, path | Sampled is the main path (Day 14, 0.4687 against 0.4106 on the TRAIN holdout) | Every GNN run from Day 15 | `configs/gnn.toml` `[path] main` |
| D5, tries | The 8 GNN tries are the top 8 stable grid settings by TRAIN-holdout PR-AUC. If those 8 are within seed noise of each other, take 8 that cover different widths, layers and aggregations instead. The reason is written in the frozen file | The first GNN validation read | `gnn.pick_tries`, `docs/model_plan_v2_gnn_tries.json` |
| D7, rule P (GNN) | Go through the tries from simplest to most complex: fewer layers, then smaller width, then mean before sum, then the larger learning rate. Pick the first try whose validation PR-AUC is at or above the lower 95% end of the best try (200 bootstrap draws) | The first GNN validation read | `gnn.rule_p` |
| D8, two fits agree | The final GNN is fitted twice. The pass line is in the settings file, and its commit hash is recorded, before the first of the two fits | The final GNN fit | `configs/gnn.toml` `[agree]`, `gnn.fits_agree` |
| D11, leak stops | Stop if any score is above 0.70, or if new accounts score above all accounts. Kept in every later run | Every GNN and tree v2 run | `train_gnn.stop_reasons` |
| D17, headline tree | Tree v2 is the headline tree **only if** the lower 95% end of its validation PR-AUC is **above 0.3929** (tree v1's validation PR-AUC). Otherwise tree v1 is the headline. Both are always reported | The first tree v2 validation read (Day 17b) | `model.headline_tree` (Day 17b), this table from 2026-12-20 |
| D20, backups | Git bundles stay outside the repo and outside any folder that syncs to a cloud | Every end of day | `C:\mulewatch-bundles` |

## What stays as it is

- The shuffled-label check uses a fixed number of epochs and scores once (approved after the Day 14 hard stop). The failed first version stays in the log.
- No TRAIN-holdout GNN number is quoted as a result. The epoch was picked on Sep 6, so those numbers are slightly optimistic.
- The neighbour budget stays 25 per direction per step. Tree v1, the split, the labels and the learning rows stay frozen.
- Test (Sep 9-10) and stress (Sep 11-18) stay locked, and `docs/test_unlock_log.md` stays at 0 entries. Zayyan approves the unlock personally.
- At most 8 validation tries for the GNN and 8 for tree v2 (`docs/model_plan_v2.json`).

## Check of D11 on the Day 14 results (done 2026-12-20)

Both stops were already in `scripts/train_gnn.py` at commit 512f5ff, the commit of the first Day 14 run, and they run after every run. Re-checked on `docs/results/gnn_runs.csv`:

- 21 rows learned from real labels (2 path runs, 3 seed runs, 16 grid runs).
- In all 21, new accounts score below all accounts.
- The highest Sep 6 PR-AUC is 0.5148, below 0.70.

Shuffled-label runs have their own stop line, and untrained networks are descriptive only.

## Hard stops (ask Zayyan)

- Before the Day 18 unlock.
- Any install, download or paid service.
- Any push. There is one request at the end of the block, after `scripts/prepush_check.py` passes.
- A run above 6,500 MiB, or any need to shrink the GNN.
- Leakage that can't be explained, a score above 0.70, or new accounts above all accounts.
- More than 8 tries, or a pre-written rule that can't be applied as written.
- Any change to a frozen file, the split, the labels, the learning rows or the budget.
- The GPU guard refusing for a reason the work itself did not cause.

## Every day ends with

Tests written first with planted bugs caught; the full suite and `scripts/prepush_check.py`; a notebook that reads saved results and checks its own numbers; an explainer section opened in headless Chrome; the docs and logs; `scripts/check_protected.py`; small commits; a bundle copy; a recap in plain words.

## Record of the commits (each made before the step it guards)

| Rule | Commit | What was read of validation by then |
|---|---|---|
| D5 rule, D7 rule P and the D8 agree line (`configs/gnn.toml` `[agree]`) | c7c22e7 | 0 GNN tries |
| D17 headline rule (the table above) | 3e16245 | 0 tree v2 reads |
| The 8 frozen GNN tries, `docs/model_plan_v2_gnn_tries.json`, sha256 `7552d3d5d73bcecda6ffd8c0783a708358681f60a176b6f38ff826fc270b4d85` | 14e4dc1 | 0 GNN tries |
| The 8 frozen tree v2 tries, `docs/model_plan_v2_tries.json`, sha256 `4ed87fbbd084ed17...` | the commit "Day 17b: the 8 tree v2 tries frozen" | 0 tree v2 reads |
| All 8 GNN tries logged, before the final GNN fit (the D8 line is older: c7c22e7) | e2d6d2a | 8 GNN tries, 0 tree v2 reads |
