# Model card v2 (DRAFT, written 2026-12-21 before the test days are opened)

**Evaluated on a public synthetic benchmark (IBM AMLworld HI-Small), on the validation days only (Sep 7-8).** These results say nothing about real bank data. None of the models is production-ready or to be used for real decisions about people or accounts. **No test or stress number exists yet.** This card is completed after the one opening of the test days (Day 18) and not changed to suit what it shows.

Sources: decisions and rules in [docs/gnn_definition.md](gnn_definition.md), [docs/tree_v2_definition.md](tree_v2_definition.md), [docs/model_definition.md](model_definition.md); numbers in [docs/results/](results/); every read of validation in [docs/validation_use_log.md](validation_use_log.md); the plan for Day 18 in [docs/day18_checklist.md](day18_checklist.md). Tree v1 has its own card, [docs/model_card.md](model_card.md).

## The three models

| | Tree v1 | Tree v2 | GNN |
|---|---|---|---|
| What | LightGBM, 15 leaves | LightGBM, same, plus regularisation | graph neural network (GINE, one convolution per direction), 64 numbers per account, 2 layers, neighbours averaged |
| Inputs | the 40 approved account columns | the same 40 | the same 40 (scaled, with empty flags) plus the transfers around the account: a 3-day graph with 10 inputs per transfer |
| Learned from | Sep 3-6 without the 15 hubs (743,830 rows, 2,800 positive) | same rows | same rows |
| Validation tries | 4 | 8 (frozen before the first look) | 8 (frozen before the first look) |
| Picked by | rule P | rule P | rule P |
| Frozen | `models/tree_day9.txt`, cut-off 0.9801 | `models/tree_v2.txt`, cut-off 3.6176 (raw score) | `models/gnn_day15.pt`, cut-off 3.6934 (raw score) |
| Reproducible | identical scores on a second fit | identical scores on a second fit | identical scores on a second fit |

The unit is an account-day: positive if the account sent or received a laundering transfer that day (docs/label_definition.md). Model files are not in git; their sha256 is in the manifests.

## Results on validation (450,244 account-days, 1,629 positive)

| View | Tree v1 | Tree v2 | GNN |
|---|---|---|---|
| PR-AUC, all (95% range) | 0.3929 (0.3685-0.4154) | 0.4543 (0.4307-0.4777) | **0.5358** (0.5133-0.5619) |
| Without the 15 hubs | 0.3995 | 0.4619 | 0.5441 |
| New accounts (never positive on Sep 3-6) | 0.3116 | 0.3839 | 0.4685 |
| Precision at 100 alerts a day | 0.90 | 1.00 | 1.00 |
| Precision at 500 alerts a day | 0.567 | 0.615 | 0.734 |
| F1 at the frozen cut-off | 0.437 | 0.474 | 0.560 |

PR-AUC guessing level: 0.0036. Best simple rule (Day 5): 0.0270.

- The paired difference between models (the same 200 re-draws of the accounts for both) is in `docs/results/compare_validation_paired.csv`: the ranges leave out 0 for GNN against each tree and for tree v2 against tree v1.
- **Headline tree by the rule of 2026-12-20 (D17): tree v2**, because the lower end of its range (0.4307) is above tree v1's 0.3929.
- Every number was used to choose a model, so all are somewhat flattering. F1 uses a cut-off chosen on the same days.

## What they find and what they miss

- All three models find 0 of 651 "unlisted" positives (laundering with no named shape) at 100 alerts a day, and about 8-11% at 1,000 a day.
- All three find almost nothing laundered by cheque, credit card, cash or Bitcoin: 0 of 208 (GNN) and 1 of 208 (tree v2) at 1,000 a day.
- At 1,000 alerts a day the GNN finds more of every named scheme than tree v1 (scatter-gather 91.8% against 75.3%). At 100 alerts a day it is mixed.
- A perfect top 100 shows how easy part of this simulator's laundering is: every one of those alerts is a named scheme paid by ACH.

## How the GNN was checked

Shuffled labels on the training days (fixed length, scored once): the first run of the frozen setting scored 0.0077 against a 0.0073 line, a hard stop. Ten scrambled runs average 0.0052 (2 above the line) and ten never-trained networks 0.0042 (1 above), so the line sits inside the noise of the check; the failed run stays in the log (docs/gnn_ablations.md). Removing parts one at a time (training days only): the model is clearly worse without the graph, without the hand-made columns, with messages only from the accounts it paid, or with a longer memory.

## Known limits

1. **Synthetic data only.** The patterns, the ACH habit and the hubs belong to a public simulator.
2. **Blind spots shared by all three:** unlisted laundering and every non-ACH payment type.
3. **Two validation days, 1,629 positives.** The ranges cover luck in which accounts were drawn, not a change of days.
4. **Tuning on validation.** All settings, cut-offs and the picks used these days, so the numbers are optimistic. Tree v2 had 8 tries but only 4 different models among them, and 4 of its 8 tries collapsed to guessing level on validation for a reason that was not investigated.
5. **Fragile training.** Tree v1 and tree v2 can both end up with exploding or collapsed scores for some settings (docs/model_card.md, docs/tree_v2_definition.md).
6. **Not comparable with published AMLworld results,** which score transactions on another split. Nothing here beats or fails to beat a published result.
7. **GNN runs on one machine.** Identical scores were shown on the same laptop and software versions only.
8. **The data licence** (CDLA-Sharing-1.0) applies to anything derived from the data; its text has not been read yet.

## Still to come (Day 18)

One opening of the test days (Sep 9-10) and the stress days (Sep 11-18) for all three models together, on the same split, labels and metrics, after Zayyan's approval. Test results are added to this card without changing the text above.
