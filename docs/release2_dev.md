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

## Independent check (2026-12-22)

Recomputed without the project's own scoring or SQL code: the PR-AUC of the first 106 logged runs, the labels of all four check days from the raw laundering flags, and all 66 partner columns for 3,000 accounts on Sep 6. Everything matched. Equal scores are counted as one group, so ties cannot change a result.

## What came out (development scores)

Sources: `release2_dev_runs.csv` (every run), `release2_dev_compare.csv` (differences), `release2_single_columns.csv`, all in `docs/results/`.

**Step 3, done.** The release 1 code still gives 0.34843 after 922 rounds on Sep 6. The hub rule finds the same 15 accounts on every check.

**Steps 4 to 6, done.** PR-AUC, average of 3 seeds (the old recipe has one seed):

| Recipe | Settings tried | Sep 5 | Sep 6 | Sep 7 | Sep 8 |
|---|---|---|---|---|---|
| Old tree v2 | - | 0.283 | 0.397 | 0.470 | 0.462 |
| Repaired tree (T2, 40 columns) | 6 | 0.306 | 0.429 | 0.513 | 0.497 |
| Partner tree (P1, 86 columns) | 6 | 0.385 | 0.515 | 0.589 | 0.573 |
| GNN (G4, chosen by the rule) | 6 | 0.150 | 0.454 | 0.542 | 0.573 |
| GNN (G6, shown beside it) | same 6 | 0.084 | 0.500 | 0.565 | 0.551 |

- Repaired tree minus old tree v2, average of the days: **+0.033** (range +0.025 to +0.045). Partner tree minus repaired tree: **+0.079** (+0.067 to +0.093). Both hold on each of the four days.
- The old recipe had a small advantage: its settings and rounds were chosen on Sep 7-8 in release 1.
- The rule left out the "activity" partner columns. They added nothing measurable. Leaving out the ACH group cost the most.
- No column alone scores above 0.05 (stop line 0.10).

**Tree against GNN, by day and seed** (PR-AUC)

| | Seed | Sep 5 | Sep 6 | Sep 7 | Sep 8 | Average |
|---|---|---|---|---|---|---|
| Partner tree | 0 | 0.391 | 0.517 | 0.586 | 0.573 | 0.517 |
| | 1 | 0.394 | 0.515 | 0.590 | 0.575 | 0.518 |
| | 2 | 0.372 | 0.512 | 0.590 | 0.572 | 0.512 |
| GNN G4 | 0 | 0.202 | 0.452 | 0.581 | 0.582 | 0.454 |
| | 1 | 0.112 | 0.488 | 0.548 | 0.563 | 0.428 |
| | 2 | 0.137 | 0.423 | 0.496 | 0.573 | 0.407 |

- GNN minus partner tree, average of the days: **-0.086** (range -0.099 to -0.071). The partner tree is clearly higher on Sep 5, 6 and 7. On Sep 8 there is no clear difference.
- GNN minus repaired tree (40 columns): -0.007 (-0.022 to +0.010), no clear difference overall. The GNN is far lower on Sep 5, clearly higher on Sep 7 and 8.
- G6 would have been chosen without Sep 5. It does not change the picture: -0.091 against the partner tree, and not clearly higher on any day.
- Labels in random order, 20 runs on Sep 6: average 0.0049, highest 0.0150, guessing 0.0037. The weakest real run scores 0.423. Passed. Two of the 20 lie above twice guessing, so release 1's stop line would have stopped on them.
- The GNN used 504 MiB of GPU memory at most.

**Why is the GNN so weak on Sep 5? Mostly its look-back inputs** (added 2026-12-23; replaces "not explained").
Fourteen inputs describe the 2 days before the scored day. A model that has seen only Sep 3-4 learns them from the
start-up burst of Sep 1-2, and Sep 5 is the first day without that burst. Blanking them on Sep 5 lifts the GNN
from 0.150 to 0.398, and the gap between seeds shrinks from 0.090 to 0.025 (`release2_gnn_shift.csv`).
That this is the burst is the likely reason, not a proven one.

**Should the look-back inputs be removed? No.** The rule was written before Sep 7-8 were run (`DECISIONS.md`):
change a recipe only if it gets better without them on both Sep 7 and Sep 8. All three get worse on both days
(3-seed averages; trees: `release2_lookback_trees.csv`).

| Model | Sep 7 with | Sep 7 without | Sep 8 with | Sep 8 without |
|---|---|---|---|---|
| GNN (G4) | 0.542 | 0.521 | 0.573 | 0.510 |
| Repaired tree | 0.513 | 0.443 | 0.497 | 0.421 |
| Partner tree | 0.589 | 0.543 | 0.573 | 0.529 |

**Known limit:** a model that has learned from only two days is weak on the next one, the GNN most of all.

Also tried on Sep 5-6, changing nothing: a falling learning rate with averaged weights does not fix Sep 5 (0.159).
A first version of the test blanked only 12 of the 14 inputs (`no_history`, my mistake); it was not run on Sep 7-8.

**What did not go as planned**
- **One seed was too few to choose a GNN setting.** The rule compares settings with seed 0, and the 0.005 margin came from tree runs. The chosen GNN setting differs by up to 0.09 between seeds on the same day; the trees differ by at most 0.02. The choice stands as committed, but it is partly luck. The HI-Medium recipe averages 3 seeds instead.
- T1, the tree without a class weight, reached a raw score of 17.9. The line was 15. It was not chosen.
- T6 had the highest average (0.439). T2 (0.435) was taken because it is within 0.005 and has half the rounds.
- At 100 alerts a day most recipes are at or near 100% precision, so this budget cannot tell them apart. 50 per 10,000 can.
