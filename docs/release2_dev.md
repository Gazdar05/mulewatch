# Release 2: how models are compared on HI-Small

Written 2026-12-22, before the first run. Settings: `configs/release2.toml`. Results: `docs/results/release2_dev_runs.csv`.

**These are development scores, not results.** Sep 7-8 already helped to choose the release 1 models. A clean test needs new data (step 7). Sep 9-18 are never read.

## Four checks instead of one

| Check day | Learns from |
|---|---|
| Mon Sep 5 | Sep 3-4 |
| Tue Sep 6 | Sep 3-5 |
| Wed Sep 7 | Sep 3-6 |
| Thu Sep 8 | Sep 3-7 |

- Transfers of Sep 1-2 serve as history only.
- For each check, the currency rates, the hubs, the scaling and the class weight are learned again from the days before it.
- The number of training rounds is fixed in advance, so the check day never decides when to stop.
- **Hubs** are accounts that sent more than 200 transfers to others in one day, counted on days before the check day. On Sep 1-6 the 15 hubs reach 997 or more on their busiest day, and no other account passes 40. Hubs are scored, but not learned from.
- Every active account of the day is scored.

## What is measured

- **PR-AUC** per day, with a range from 200 re-draws of whole **rings** (accounts linked by laundering that day), because members of a ring are not separate evidence.
- **Precision and recall at three daily budgets:** 100 alerts, 5 per 10,000 active accounts, and 50 per 10,000. On HI-Small 5 per 10,000 is close to 100 alerts.
- Three seeds for each chosen setting, shown separately.

## How a setting is chosen

Three recipes get **6 distinct settings each**: the repaired tree, the tree with partner columns, and the GNN. The highest mean PR-AUC over the four days wins (seed 0). Settings within 0.005 of the best count as equal, and then the simplest is taken.

One imbalance remains: the partner tree inherits the setting chosen for the tree, and the GNN starts from the setting chosen in release 1 out of 16 grid settings and 8 validation tries.
