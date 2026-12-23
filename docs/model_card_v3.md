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

*Filled in when training has finished.*

## Checks before the test
| Check | Outcome |
|---|---|
| One column alone above 0.10 | passed, highest 0.047 (`payer_max_ach_share`) |
| Trees with labels in random order, 20 runs | **FAILED as written**: average 0.01111, line 0.01077 |
| GNN with labels in random order, 3 runs | passed: average 0.00864, line 0.01077, highest 0.0128, lowest real GNN 0.689. Only 3 runs, so a weak check |

**About the failed check.** The line was set at 2 times guessing. A score made from the columns with random weights, which never saw a label, already averages 2.00 times guessing on that day, so the line cannot tell "learned nothing" from "learned something". The worst shuffled run scores 0.022 and the real tree about 0.67. We found no sign of leakage. The check stays recorded as failed and the line was not moved ([DECISIONS.md](DECISIONS.md), 2026-12-23).

## Known limits
1. **One simulator.** Its habits, such as laundering by ACH, are learned along with the laundering.
2. **Yesterday's labels are assumed known today.** Real investigations take far longer.
3. **Trained once on six days.** The models are not trained again before the test, up to eight days later.
4. **F1 may fit badly.** Its cut-off comes from a Friday to Sunday and is used from Monday to Friday.
5. **Laundering without a named pattern** was almost invisible on HI-Small.
6. **A young GNN is weak:** with only two learning days it scored 0.15 on HI-Small Sep 5, against 0.39 for the partner tree.
