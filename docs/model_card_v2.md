# Model card v2: the three release 1 models

**Status: complete (release 1).** The test days were opened once, on 2026-12-21; those results are at the end. The validation part was written before the opening and is unchanged, so its sentences about "no test number yet" describe that moment.

**Notes added by the audit of 2026-12-22** (nothing below is edited):

- **The trees had a setup fault.** Positives were weighted about 261 times, but LightGBM started from the unweighted base rate, so its first steps were far too large. This explains the exploding scores, and probably the four collapsed tries (not tested directly). On the training days, one switch moved tree v1's Sep 6 PR-AUC from 0.348 to 0.412.
- **So "the GNN is clearly higher" holds for these frozen models only.** It does not show that a graph network is needed. Release 2 compares it with a repaired tree that also sees simple facts about an account's partners.
- **Most of the best alerts belong to laundering already under way.** Of the GNN's 197 correct alerts at 100 a day on the test days, about 160 touch an attempt that began before Sep 9 (28% of those positives found, 4% of all others; `compare_test.csv`, views `continuing` and `other`).
  - *Correction, 2026-12-24:* "all others" mixed two groups. The GNN found 37 of 278 (13%) in named patterns that began on the test days, and 0 of 648 without a named pattern.
- **The ranges are too narrow.** They redraw accounts one by one, but positives come in rings. They also cover neither the training seed nor a change of days.
- **The setup assumes yesterday's labels are known today.** Real investigations take much longer.

**Evaluated on a public synthetic benchmark (IBM AMLworld HI-Small), on the validation days only (Sep 7-8).** These results say nothing about real bank data. None of the models is production-ready or to be used for real decisions about people or accounts. **No test or stress number exists yet** *(true when written; see the status above)*. This card is completed after the one opening of the test days (Day 18) and not changed to suit what it shows.

**Update 2026-12-21:** the test and stress days were opened once; see "Results on the test days" at the end. Everything above that section was written before the opening and is unchanged.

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
8. **The data licence** (CDLA-Sharing-1.0) applies to anything derived from the data; its text has not been read yet. *(Update 2026-12-21: read; see docs/data_card.md.)*

## Still to come (Day 18)

One opening of the test days (Sep 9-10) and the stress days (Sep 11-18) for all three models together, on the same split, labels and metrics, after Zayyan's approval. Test results are added to this card without changing the text above.

## Results on the test days (Day 18, opened once on 2026-12-21)

Opened once, for all three models together, after Zayyan's approval (`docs/test_unlock_log.md`: one line for test, one for stress). Nothing was changed after the opening: same models, cut-offs, metrics and views as on validation. Sources: `docs/results/compare_test*.csv`, `docs/results/compare_stress.csv`. Evaluated on a public synthetic benchmark.

**Test days Sep 9-10 (494,707 account-days, 1,499 positive)**

| View | Tree v1 | Tree v2 | GNN |
|---|---|---|---|
| PR-AUC, all (95% range) | 0.2827 (0.2627-0.3056) | 0.3677 (0.3443-0.3901) | **0.4027** (0.3795-0.4263) |
| Sep 9 alone | 0.1809 | 0.2726 | 0.3376 |
| Sep 10 alone | 0.4613 | 0.4961 | 0.5484 |
| Without the 15 hubs | 0.2867 | 0.3729 | 0.4082 |
| New accounts (never positive on Sep 3-6) | 0.2688 | 0.3516 | 0.3867 |
| Precision at 100 alerts a day | 0.855 | 0.930 | 0.985 |
| Precision at 500 alerts a day | 0.447 | 0.519 | 0.577 |
| Recall at 100 alerts a day (best possible 0.1334) | 0.1141 | 0.1241 | 0.1314 |
| F1 at the frozen cut-off | 0.327 | **0.417** | 0.380 |

PR-AUC guessing level: 0.0030. Best simple rule: counterparties today 0.0260 (ACH count 0.0257).

Paired difference in PR-AUC (the same 200 re-draws of the accounts; `compare_test_paired.csv`). By the wording rule Zayyan approved on 2026-12-21, "clearly higher" only when the range leaves out 0:

| Comparison | All accounts | Without hubs | Wording |
|---|---|---|---|
| GNN minus tree v2 (the headline tree) | +0.0350 (0.0209 to 0.0509) | +0.0353 (0.0151 to 0.0521) | the GNN is clearly higher |
| GNN minus tree v1 | +0.1200 (0.1021 to 0.1384) | +0.1215 (0.0995 to 0.1396) | the GNN is clearly higher |
| Tree v2 minus tree v1 | +0.0850 (0.0716 to 0.0994) | +0.0862 (0.0722 to 0.1008) | tree v2 is clearly higher |

What this says, plainly:

- **The order is the same as on validation, but every model is lower.** GNN 0.5358 to 0.4027, tree v2 0.4543 to 0.3677, tree v1 0.3929 to 0.2827. No number crossed the stop lines written before the opening (above 0.70, or more than 0.15 above validation).
- **The GNN's lead over the headline tree shrank** from +0.0814 on validation to +0.0350 on test. It is still above 0 in every re-draw, but it is a small lead on two days.
- **On F1 at the frozen cut-off, tree v2 is higher than the GNN** (0.417 against 0.380). The GNN's cut-off, chosen on validation, flags 1,609 account-days on Sep 9 but 477 on Sep 10: its scores moved between days, so a fixed cut-off fits one day and not the other. Ranking (PR-AUC, alerts a day) favours the GNN; a fixed yes/no line favours tree v2.
- **Sep 9 is much harder than Sep 10 for all three.** Two test days are not enough to say why.
- **The blind spots stay.** All three find 0 of 648 unlisted positives at 100 alerts a day (4-8% at 1,000). Of the 169 positives paid by something other than ACH, the GNN and tree v1 find 2 each and tree v2 0 at 1,000 alerts a day.

**Stress days Sep 11-18 (922 positives), share of positives flagged at the frozen cut-off** (the only stress number allowed, Day 5 decision)

| Tree v1 | Tree v2 | GNN | Random rule | ACH share rule |
|---|---|---|---|---|
| 0.701 | 0.730 | 0.824 | 1.000 | 1.000 |

This number cannot rank the models on its own. The random rule and the ACH-share rule reach 100% because their frozen cut-offs are low enough to flag every stress positive, and how many accounts each model flags on the stress days was not recorded (precision on stress is not reported, by the Day 5 rule). It shows only that the models still flag most stress positives at their validation cut-offs; it does not show how many alerts that costs.

Added limits:

9. **Test is two days, 1,499 positives.** The ranges cover luck in which accounts were drawn, not a change of days, and the two test days differ a lot.
10. **Scores drift between days.** A cut-off frozen on validation flags very different numbers of accounts on different days (GNN: 1,609 on Sep 9, 477 on Sep 10).
11. **Stress share without the alert count** says little (see above).
