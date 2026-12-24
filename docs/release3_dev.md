# HI-Large: development results

Aug 8 - Sep 18 only, by the committed [rules](hi_large_recipe.md) (`scripts/hi_large_dev.py`, `scripts/hi_large_gnn.py`). **These days choose settings, so nothing here is a final result.** The sealed weeks were not used: their labels are not in the database. Evaluated on a public synthetic benchmark. Scores may not be compared with HI-Small or HI-Medium: other days, other base rates.

## Leak checks
| Check | Line | Seen | Verdict |
|---|---|---|---|
| All labels and later transfers removed, Aug 12 and Sep 6 rebuilt | identical inputs | identical | passed |
| Each of the 86 columns alone, 42 days | stop above 0.10 | highest 0.049 (`payer_mean_ach_share`, Sep 17) | passed |
| 20 trees on shuffled labels, scored on Sep 11 | average at most 0.030 | average 0.010, highest 0.017 (real model 0.667, guessing 0.006) | passed |
| Any score above 0.80 | stop | highest single day so far 0.669 | passed |

We found no sign of leakage. That is not proof that there is none.

## Row 1. How many days to learn from: 6 stay
Partner tree, 3 seeds, labels 7 days late, 14 check days (Aug 29 - Sep 11).

| Learn from | Average PR-AUC of single seeds |
|---|---|
| **6 days** | 0.5559 |
| 7 days | 0.5584 |
| 14 days | 0.5603 |

- 14 days score 0.0044 higher (0.0034 to 0.0057, seeds averaged). That is a real difference but a small one, and under the 0.005 the rule asks for. **The shortest stays.** It was close, and the line was not moved.
- Most of the gain sits on three days: Aug 29, Aug 31 and Sep 5. On the other days it is between -0.001 and +0.005.
- A Friday among the learning days (7 days) did not help Fridays: 0.433 against 0.438 on Sep 2, and 0.523 on both on Sep 9. The idea from HI-Medium, that Fridays are weak because no Friday was learned from, is **not supported**.

## A weak spot to expect in the final test: the month end
| Day (6 learning days) | Accounts active | PR-AUC | Right at 50 per 10,000 alerts |
|---|---|---|---|
| Wed Aug 31, month end | 1,577,349 | 0.173 | 15% |
| Fri Sep 2 | 1,421,783 | 0.438 | 28% |
| Fri Sep 9 | 1,394,932 | 0.523 | 32% |
| the other 11 days | 0.59M to 0.90M | 0.51 to 0.67 | 39% to 72% |

On Aug 31 far more normal accounts are busy, but there is no more laundering. Sep 30 is sealed, and is a month end **and** a Friday. The final models learn from Sep 13-18, which has no month end. So a low score on Sep 30 is likely. Written before any opening; the recipe is not changed for it.

## Row 2. Retraining: never
Partner tree, 6 learning days, 14 check days. Seed 0; average of the daily PR-AUC.

| Labels arrive | Never retrain | Weekly | Daily |
|---|---|---|---|
| Same day | 0.560 | 0.553 | 0.543 |
| 1 day late | 0.559 | 0.553 | 0.556 |
| 3 days late | 0.551 | 0.549 | 0.555 |
| **7 days late** (the final test) | **0.555** | 0.559 | 0.542 |

- At 7 days, weekly is 0.0037 above never (0.0031 to 0.0042), under the 0.005 the rule asks for. Daily is 0.013 below (-0.014 to -0.012). **The model is not retrained.**
- Lateness costs little here: no retraining at all is within 0.005 of anything tried at 7 days.
- **Labels known only for alerted accounts** (weekly, 7 days late): 0.555 against 0.559 with all labels, 0.0042 less (0.0031 to 0.0053), with about half the positives to learn from. This chooses nothing.
- This says something about this simulator only. Its laundering may change far less over a few weeks than real laundering does.

## Row 3. Average of tree and GNN: kept
Each recipe is one list with its 3 seeds averaged. PR-AUC, average of the days, with the range.

| Recipe | Aug 29 - Sep 11 (check) | Sep 12-18 (confirming, looked at once) |
|---|---|---|
| Partner tree | 0.558 (0.526-0.591) | 0.584 (0.570-0.601) |
| GNN | 0.568 (0.539-0.600) | 0.627 (0.614-0.642) |
| **Average** | **0.594 (0.563-0.627)** | **0.642 (0.628-0.657)** |
| One tree + one GNN | 0.581 (0.551-0.613) | 0.629 (0.616-0.645) |

- The average beats the partner tree by 0.036 (0.034 to 0.038) on the check weeks, on 13 of 14 days, and by 0.057 (0.055 to 0.060) on all 7 confirming days.
- It beats the GNN by 0.026 on 14 of 14 check days and by 0.015 on 7 of 7 confirming days.
- **The month end again:** on Aug 31 the GNN scores 0.082, the tree 0.185 and the average 0.138. That is the one day the average lost to the tree.
- **The GNN depends much on its seed on hard days:** Sep 16 gives 0.339, 0.475 and 0.536; Sep 2 gives 0.305, 0.330 and 0.424. Sep 30 is sealed and is a month end and a Friday, so this is where the average could lose.
- GPU peak of the training was under 270 MiB per process.

## Rows 4 and 5
- **Second look:** not tried, because step C on HI-Medium had already dropped it.
- **Edge numbering:** not tried. The rules allow it only if there is time. It needs new code and many more trainings, and Zayyan asked on Dec 24 to finish as soon as possible. So nothing is known about whether it would help.

## What goes into the sealed test
Two recipes: the **control** (the release 2 headline, partner tree) and the **average**. By the frozen rule the average takes the headline only if it wins at least 17 of 21 days with its range above zero.
