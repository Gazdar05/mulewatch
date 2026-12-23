# Model card v3: the three release 2 recipes

**Status 2026-12-24: final. The test days were opened once, with Zayyan's approval ([opening log](hi_medium_opening_log.md)). The headline model is the partner tree.** Evaluated on a public synthetic benchmark (IBM AMLworld). It says nothing about real banks and is not meant for decisions about people.

## What the models do
Each evening they rank every account that was active that day. A high place means "check this account first". A positive label means the account sent or received a laundering transfer that day. It does not say who is a mule.

| | Repaired tree | Partner tree | GNN |
|---|---|---|---|
| What | LightGBM, 15 leaves | the same tree | graph neural network, 2 layers |
| Sees | 40 facts about the account | those, plus 46 facts about the accounts it traded with | the 40 facts, plus the transfers around the account |
| Learned from | HI-Medium Sep 3-8, without the 15 hubs | same | same |
| Settings tried on HI-Small | 6 | 6 | 6 |
| Training length and F1 cut-off | chosen on HI-Medium Sep 9-11 | same | same |
| Seeds | 3 | 3 | 3 |

Recipe, frozen before the download: [hi_medium_recipe.md](hi_medium_recipe.md). Data: [data_card.md](data_card.md).

## Results on the test days (HI-Medium Sep 12-16)
**Headline: the partner tree.** Against the GNN the frozen wording is **"the tree is clearly higher"**, because the whole range of the average difference is below 0. Both rules were written before the data was downloaded.

- The partner tree clearly beats the repaired tree: higher on 5 of 5 days.
- The GNN is lower than the partner tree on average, but not on every day: it is about 0.02 higher on Sep 13, 14 and 15, and clearly lower on Monday Sep 12 and Friday Sep 16. The gap on average is small.
- The first run died without a message before any score was shown. The same frozen models and code were started again ([DECISIONS.md](DECISIONS.md), 2026-12-24). This is the only result there is.

Brackets: the middle 95% of 200 re-draws of whole rings. Guessing scores 0.003 to 0.004. Tables made by `scripts/results_tables.py test`.

| PR-AUC (3 seeds averaged) | Sep 12 | Sep 13 | Sep 14 | Sep 15 | Sep 16 | average |
| --- | --- | --- | --- | --- | --- | --- |
| Repaired tree | 0.491 (0.461 to 0.521) | 0.561 (0.530 to 0.589) | 0.554 (0.526 to 0.581) | 0.538 (0.507 to 0.569) | 0.335 (0.311 to 0.358) | 0.496 (0.475 to 0.517) |
| Partner tree | 0.597 (0.569 to 0.629) | 0.639 (0.606 to 0.667) | 0.632 (0.606 to 0.656) | 0.618 (0.585 to 0.649) | 0.410 (0.383 to 0.436) | 0.579 (0.557 to 0.602) |
| GNN | 0.529 (0.500 to 0.559) | 0.661 (0.632 to 0.690) | 0.655 (0.628 to 0.678) | 0.638 (0.607 to 0.668) | 0.360 (0.335 to 0.389) | 0.569 (0.546 to 0.591) |

| Difference | Sep 12 | Sep 13 | Sep 14 | Sep 15 | Sep 16 | average |
| --- | --- | --- | --- | --- | --- | --- |
| Partner tree minus Repaired tree | +0.105 (+0.097 to +0.115) | +0.078 (+0.071 to +0.085) | +0.078 (+0.071 to +0.085) | +0.080 (+0.073 to +0.086) | +0.075 (+0.063 to +0.086) | +0.083 (+0.079 to +0.087) |
| GNN minus Partner tree | -0.068 (-0.078 to -0.058) | +0.022 (+0.016 to +0.029) | +0.023 (+0.017 to +0.030) | +0.020 (+0.012 to +0.027) | -0.050 (-0.062 to -0.038) | -0.010 (-0.015 to -0.006) |
| GNN minus Repaired tree | +0.038 (+0.024 to +0.052) | +0.100 (+0.092 to +0.110) | +0.102 (+0.091 to +0.111) | +0.100 (+0.088 to +0.108) | +0.024 (+0.012 to +0.037) | +0.073 (+0.067 to +0.079) |

| Average over days and seeds | precision / recall at 100 | precision / recall at 5 per 10,000 | precision / recall at 50 per 10,000 | F1 |
| --- | --- | --- | --- | --- |
| Repaired tree | 1.000 / 0.028 | 0.966 / 0.133 | 0.383 / 0.514 | 0.495 |
| Partner tree | 0.998 / 0.028 | 0.982 / 0.136 | 0.433 / 0.583 | 0.577 |
| GNN | 0.999 / 0.028 | 0.976 / 0.135 | 0.422 / 0.565 | 0.549 |

| PR-AUC of seeds 0 / 1 / 2 | Sep 12 | Sep 13 | Sep 14 | Sep 15 | Sep 16 |
| --- | --- | --- | --- | --- | --- |
| Repaired tree | 0.491 / 0.491 / 0.492 | 0.561 / 0.560 / 0.561 | 0.555 / 0.554 / 0.553 | 0.539 / 0.538 / 0.537 | 0.332 / 0.337 / 0.337 |
| Partner tree | 0.597 / 0.597 / 0.596 | 0.639 / 0.638 / 0.640 | 0.632 / 0.632 / 0.632 | 0.619 / 0.618 / 0.617 | 0.407 / 0.410 / 0.413 |
| GNN | 0.538 / 0.507 / 0.543 | 0.661 / 0.660 / 0.663 | 0.653 / 0.656 / 0.657 | 0.636 / 0.638 / 0.638 | 0.355 / 0.352 / 0.372 |

**What is found, at 50 alerts per 10,000 accounts** (about 4,500 alerts on Monday to Thursday, 7,107 on Friday):

| Share found | Named pattern, already running | Named pattern, new that day | No named pattern |
| --- | --- | --- | --- |
| Repaired tree | 81% | 76% | 8% |
| Partner tree | 91% | 86% | 9% |
| GNN | 91% | 81% | 6% |
| Share of all positives | 49% | 11% | 39% |

**What was worse than expected**
- **Friday Sep 16 is weak for every model.** At 50 alerts per 10,000, 27% of the partner tree's alerts are right, against 45% to 49% on the other days. The models learned from Saturday Sep 3 to Thursday Sep 8, so they never saw a Friday, and 1.42 million accounts were active instead of about 0.9 million.
- **The GNN fell more than the trees** from the set-up days: average 0.609 there, 0.569 here. The partner tree went from 0.602 to 0.579. Its three seeds also differ a lot on Monday (0.507 to 0.543).
- **Laundering without a named pattern is still almost invisible,** and it is 39% of all positives.
- **Precision at 100 alerts looks perfect and says little.** There are about 3,600 positives a day, so the first 100 are the easiest ones and hold under 3% of them.

The highest single score is 0.663, below the 0.80 line that would have needed an explanation first.

## Set-up days (Sep 9-11)
These days chose the training lengths and cut-offs, so **their scores are not results**.

Chosen lengths: 600 rounds for both trees, 20 epochs for the GNN. Brackets: the middle 95% of 200 re-draws of whole rings. Tables made by `scripts/results_tables.py setup`.

| PR-AUC (3 seeds averaged) | Sep 9 | Sep 10 | Sep 11 | average |
| --- | --- | --- | --- | --- |
| Repaired tree | 0.384 (0.355 to 0.413) | 0.606 (0.575 to 0.631) | 0.608 (0.577 to 0.639) | 0.533 (0.509 to 0.558) |
| Partner tree | 0.463 (0.430 to 0.494) | 0.669 (0.639 to 0.693) | 0.675 (0.646 to 0.704) | 0.602 (0.575 to 0.626) |
| GNN | 0.451 (0.416 to 0.481) | 0.681 (0.654 to 0.704) | 0.695 (0.667 to 0.723) | 0.609 (0.582 to 0.632) |

| Difference | Sep 9 | Sep 10 | Sep 11 | average |
| --- | --- | --- | --- | --- |
| Partner tree minus Repaired tree | +0.079 (+0.069 to +0.088) | +0.063 (+0.057 to +0.070) | +0.067 (+0.060 to +0.075) | +0.069 (+0.064 to +0.074) |
| GNN minus Partner tree | -0.013 (-0.021 to -0.003) | +0.012 (+0.006 to +0.019) | +0.020 (+0.012 to +0.028) | +0.007 (+0.002 to +0.011) |
| GNN minus Repaired tree | +0.066 (+0.054 to +0.078) | +0.075 (+0.067 to +0.084) | +0.087 (+0.078 to +0.097) | +0.076 (+0.069 to +0.082) |

| Average over days and seeds | precision / recall at 100 | precision / recall at 5 per 10,000 | precision / recall at 50 per 10,000 | F1 |
| --- | --- | --- | --- | --- |
| Repaired tree | 1.000 / 0.030 | 0.963 / 0.121 | 0.486 / 0.529 | 0.538 |
| Partner tree | 1.000 / 0.030 | 0.978 / 0.124 | 0.537 / 0.589 | 0.601 |
| GNN | 0.997 / 0.030 | 0.983 / 0.125 | 0.543 / 0.587 | 0.609 |

| PR-AUC of seeds 0 / 1 / 2 | Sep 9 | Sep 10 | Sep 11 |
| --- | --- | --- | --- |
| Repaired tree | 0.382 / 0.385 / 0.386 | 0.605 / 0.606 / 0.606 | 0.608 / 0.609 / 0.608 |
| Partner tree | 0.459 / 0.464 / 0.466 | 0.666 / 0.669 / 0.671 | 0.676 / 0.674 / 0.675 |
| GNN | 0.454 / 0.438 / 0.461 | 0.691 / 0.672 / 0.681 | 0.699 / 0.689 / 0.697 |

- The partner tree is ahead of the repaired tree on all three days.
- The GNN is ahead of the partner tree on Sep 10 and 11 and behind on Sep 9. Its average lead is small and its range is just above 0, but it wins only 2 of 3 days. By the frozen rule that is **"no clear difference"**, and the simpler partner tree would be the headline. The test days decide, not these.
- F1 is flattered here: its cut-offs were chosen on these same days.
- **These days say little about the level of the test scores.** The test days are Monday to Friday; two of the three days here are a weekend. The one working day, Friday Sep 9, scores far lower for every model, but it is not a typical working day either: 1,393,513 accounts were active, against about 900,000 on each of Sep 5-8, and 10 of 86 columns moved a lot against those days, mostly the "new partner" ones ([drift file](results/hi_medium_drift.csv)). Scores near 0.45 are therefore possible, and so is anything up to the weekend level.
- **Mostly laundering already under way.** With 50 alerts per 10,000 accounts, the partner tree finds 91% of the positives in rings that began on an earlier day, but 25% of the others. Of positives in a named pattern it finds 90%, of those without one 5%.
  - **Correction, 2026-12-24:** "the others" mixed two very different groups, so 25% was misleading. Split properly, the partner tree finds: already running 91%, new that day 86%, no named pattern 5%. New rings are not the problem; laundering without a named pattern is.

## Checks before the test
| Check | Outcome |
|---|---|
| One column alone above 0.10 | passed, highest 0.047 (`payer_max_ach_share`) |
| Trees with labels in random order, 20 runs | **FAILED as written**: average 0.01111, line 0.01077 |
| GNN with labels in random order, 3 runs | passed: average 0.00864, line 0.01077, highest 0.0128, lowest real GNN 0.689. Only 3 runs, so a weak check |

**About the failed check.** The line was set at 2 times guessing. A score made from the columns with random weights, which never saw a label, already averages 2.00 times guessing on that day, so the line cannot tell "learned nothing" from "learned something". The worst shuffled run scores 0.022 and the real tree about 0.67. The shuffled trees had 150 rounds, because the final 600 had not been chosen yet. We found no sign of leakage. The check stays recorded as failed and the line was not moved ([DECISIONS.md](DECISIONS.md), 2026-12-23).

## Known limits
1. **One simulator.** Its habits, such as laundering by ACH, are learned along with the laundering.
2. **Yesterday's labels are assumed known today.** Real investigations take far longer.
3. **Trained once on six days.** The models are not trained again before the test, up to eight days later.
4. **F1 may fit badly.** Its cut-off comes from a Friday to Sunday and is used from Monday to Friday.
   No Friday was among the learning days, and both Fridays scored lowest.
5. **Laundering without a named pattern** was almost invisible on HI-Small, and is on HI-Medium too.
6. **A young GNN is weak:** with only two learning days it scored 0.15 on HI-Small Sep 5, against 0.39 for the partner tree.
