# Model card v3: the three release 2 recipes

**Status 2026-12-23: DRAFT. The final test has not been run, so every test number says "pending".** Evaluated on a public synthetic benchmark (IBM AMLworld). It says nothing about real banks and is not meant for decisions about people.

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
**Pending.** The days are sealed until Zayyan approves the one opening. PR-AUC with its range, results per day and seed, precision and recall at three alert budgets, and F1 will be added here, whatever they show.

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
5. **Laundering without a named pattern** was almost invisible on HI-Small.
6. **A young GNN is weak:** with only two learning days it scored 0.15 on HI-Small Sep 5, against 0.39 for the partner tree.
