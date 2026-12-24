# Resume facts: measured numbers only

Every number here comes from a measured result in this repo; the source is given next to it. The test days (Sep 9-10) and stress days (Sep 11-18) were opened **once**, on 2026-12-21, for all three frozen models together. **The test numbers are the ones to quote**; validation numbers are kept next to them for comparison.

Always say "evaluated on a public synthetic benchmark (IBM AMLworld HI-Small)". Never "accuracy", never "production-ready", never "detects money laundering in real banks".

> **Added 2026-12-22 (audit).** (1) Quote the GNN's lead only together with: "the trees had a setup fault, found later; a fair rematch is release 2". (2) Investigator: **16 of 20** held-out questions right, not 17. (3) At 100 alerts a day most correct alerts belong to attempts already under way before the test days.

## Added 2026-12-25: release 2, the numbers to quote now

HI-Medium, test days Sep 12-16, opened once after three recipes were frozen ([model card](model_card_v3.md)). Say "evaluated on a public synthetic benchmark (IBM AMLworld HI-Medium)". The release 1 numbers further down are older, from other data, and may not be compared with these.

| Model | PR-AUC, average of 5 days (95% range) | F1 | Precision / recall at 50 alerts per 10,000 accounts |
|---|---|---|---|
| Tree with partner columns | **0.579** (0.557-0.602) | 0.577 | 0.43 / 0.58 |
| Graph neural network | 0.569 (0.546-0.591) | 0.549 | 0.42 / 0.57 |
| Repaired tree | 0.496 (0.475-0.517) | 0.495 | 0.38 / 0.51 |

- Partner columns: +0.083 (0.079 to 0.087), higher on 5 of 5 days.
- Say the weak points too: Friday Sep 16 is far lower (0.410), and only 9% of positives without a named pattern are found.
- HI-Large scores are development scores until its test is opened. Do not quote them.

## Rules for using these numbers

- **PR-AUC is not accuracy.** With about 0.36% positives among the scored account-days (validation: 1,629 of 450,244; `docs/results/compare_validation.csv`), a model that flags nobody is 99.6% "accurate". PR-AUC measures how well positives are ranked above negatives; guessing scores about the positive rate (0.0036 on validation).
- **Always give the range.** Each PR-AUC has a 95% range from 200 re-draws of the accounts. It covers luck in which accounts were seen, not a change of days.
- **Validation numbers carry selection optimism.** Each model picked its final setting out of several tries on these same days (tree v1: 4 tries, tree v2 and the GNN: 8 each), so the test numbers may come out lower.
- **Not comparable with published AMLworld results.** This project scores accounts per day; published results score single transactions. Different unit, different label rule, so no "beats the paper" claim (CLAUDE.md rule 6).
- **Never quote a training-holdout number as a result.** Those numbers were used to choose settings.

## The data (docs/day1_validation.md)

- 5,078,345 synthetic transfers, 5,177 of them laundering (1 in 981), re-counted after download.
- Temporal split: learn on Sep 1-6, tune on Sep 7-8, test on Sep 9-10, plus Sep 11-18 as a separate stress part (docs/split_definition.md).

## Test results, Sep 9-10: the numbers to quote (docs/results/compare_test.csv, docs/results/compare_test_paired.csv)

494,707 account-days, 1,499 positive (0.30%). Seen once, after every model, setting and cut-off was frozen.

| Model | PR-AUC (95% range) | Without the 15 hubs | Accounts never positive in training | F1 at the frozen cut-off | Precision at 100 alerts a day |
|---|---|---|---|---|---|
| Graph neural network | **0.4027** (0.3795-0.4263) | 0.4082 | 0.3867 | 0.380 | 0.985 |
| Tree v2 | 0.3677 (0.3443-0.3901) | 0.3729 | 0.3516 | **0.417** | 0.930 |
| Tree v1 | 0.2827 (0.2627-0.3056) | 0.2867 | 0.2688 | 0.327 | 0.855 |
| Best simple rule (counterparties today) | 0.0260 (0.0173-0.0374) | | | | |

- Guessing scores 0.0030. Best possible recall at 100 alerts a day is 13.3%; the GNN reaches 13.1%.
- Paired difference (same 200 re-draws): GNN minus tree v2 = +0.0350 (0.0209 to 0.0509); GNN minus tree v1 = +0.1200 (0.1021 to 0.1384); tree v2 minus tree v1 = +0.0850 (0.0716 to 0.0994). By the wording rule Zayyan approved before the opening, the GNN is clearly higher than both trees on PR-AUC.
- Say it honestly: the GNN's lead over the better tree shrank from +0.081 on validation to +0.035 on test, and on F1 at a fixed cut-off tree v2 is higher. Sep 9 is much harder than Sep 10 for all three (GNN 0.3376 against 0.5484).
- Stress days (922 positives): share flagged at the frozen cut-off GNN 0.824, tree v2 0.730, tree v1 0.701. A random rule reaches 1.000, so this share does not rank models. Do not quote it as a performance number.

Example wording: "On a public synthetic benchmark (IBM AMLworld HI-Small), a graph neural network reached a test PR-AUC of 0.40 (95% range 0.38-0.43) against 0.37 for a tuned gradient-boosted tree, with the test window opened once after all models were frozen. A later audit found a setup fault in the trees, so a fair rematch is in progress."

## Validation results, Sep 7-8 (docs/results/compare_validation.csv, docs/results/compare_validation_paired.csv)

| Model | PR-AUC (95% range) | Without the 15 hub accounts | Accounts never positive in training | Minority-class F1 at the frozen cut-off | Precision at 100 alerts a day |
|---|---|---|---|---|---|
| Graph neural network (GINE, 2 layers, width 64) | 0.5358 (0.5133-0.5619) | 0.5441 | 0.4685 | 0.560 | 1.00 |
| Tree v2 (regularised LightGBM) | 0.4543 (0.4307-0.4777) | 0.4619 | 0.3839 | 0.474 | 1.00 |
| Tree v1 (LightGBM) | 0.3929 (0.3685-0.4154) | 0.3995 | 0.3116 | 0.437 | 0.90 |
| Best simple rule (counterparties today) | 0.0270 (0.0176-0.0389) | | | | |

- At 100 alerts a day the best possible recall is 12.3% (200 alerts over 2 days against 1,629 positives). The GNN and tree v2 reach it; tree v1 reaches 11.0%.
- Paired difference in PR-AUC over the same 200 re-draws: GNN minus tree v2 = +0.0814 (0.0644 to 0.1034); GNN minus tree v1 = +0.1429 (0.1238 to 0.1642); tree v2 minus tree v1 = +0.0615 (0.0470 to 0.0745). Wording such as "clearly higher" waits for Zayyan's approval of the wording rule (docs/day18_checklist.md).

## Limits (docs/model_card_v2.md)

- All three models find 0 of 651 (validation) and 0 of 648 (test) positives whose laundering has no named shape ("unlisted") at 100 alerts a day.
- All three find almost none of the laundering paid by cheque, credit card, cash or Bitcoin: on validation 0 of 208 (GNN) and 1 of 208 (tree v2), on test at most 2 of 169, even at 1,000 alerts a day. What they catch is mostly ACH laundering in the named shapes.
- The data come from a simulator: the payment-type habits and the hub accounts belong to it, not to real banks.

## Engineering facts (measured)

- Leakage controls: temporal split saved with checksums; the test days are locked in code and every opening is logged (docs/test_unlock_log.md: one test and one stress opening, on Day 18); every validation read is logged (30 so far, docs/validation_use_log.md); tests with deliberately planted bugs for each module (for example 22 of 22 caught for the comparison code). "Found no sign of leakage" in these checks, which is not proof that there is none.
- Shuffled-label checks: tree v2 0.0034-0.0036 with scrambled labels (docs/tree_v2_definition.md). The frozen GNN's first shuffled run scored 0.0077 against a 0.0073 line; a diagnosis found the line inside the noise of the check (docs/gnn_ablations.md). Report both, not only the pass.
- GPU: the frozen GNN trains in 294 MiB peak (sampled) or 5,019 MiB peak (full graph) on an 8 GB laptop card (docs/gnn_profile.md).
- Tests: 511 passed in the full run with PyTorch, and 464 passed (47 skipped) without it, on 2026-12-21 after the opening.
