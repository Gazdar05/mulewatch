# Resume facts: measured numbers only

Every number here comes from a measured result in this repo; the source is given next to it. **Validation only so far: the test days (Sep 9-10) have not been opened**, so there is no test number yet. When the test is opened, its numbers are added here as they come out, next to these, not instead of them.

Always say "evaluated on a public synthetic benchmark (IBM AMLworld HI-Small)". Never "accuracy", never "production-ready", never "detects money laundering in real banks".

## Rules for using these numbers

- **PR-AUC is not accuracy.** With about 0.36% positives among the scored account-days (validation: 1,629 of 450,244; `docs/results/compare_validation.csv`), a model that flags nobody is 99.6% "accurate". PR-AUC measures how well positives are ranked above negatives; guessing scores about the positive rate (0.0036 on validation).
- **Always give the range.** Each PR-AUC has a 95% range from 200 re-draws of the accounts. It covers luck in which accounts were seen, not a change of days.
- **Validation numbers carry selection optimism.** Each model picked its final setting out of several tries on these same days (tree v1: 4 tries, tree v2 and the GNN: 8 each), so the test numbers may come out lower.
- **Not comparable with published AMLworld results.** This project scores accounts per day; published results score single transactions. Different unit, different label rule, so no "beats the paper" claim (CLAUDE.md rule 6).
- **Never quote a training-holdout number as a result.** Those numbers were used to choose settings.

## The data (docs/day1_validation.md)

- 5,078,345 synthetic transfers, 5,177 of them laundering (1 in 981), re-counted after download.
- Temporal split: learn on Sep 1-6, tune on Sep 7-8, test on Sep 9-10, plus Sep 11-18 as a separate stress part (docs/split_definition.md).

## Validation results, Sep 7-8 (docs/results/compare_validation.csv, docs/results/compare_validation_paired.csv)

| Model | PR-AUC (95% range) | Without the 15 hub accounts | Accounts never positive in training | Minority-class F1 at the frozen cut-off | Precision at 100 alerts a day |
|---|---|---|---|---|---|
| Graph neural network (GINE, 2 layers, width 64) | 0.5358 (0.5133-0.5619) | 0.5441 | 0.4685 | 0.560 | 1.00 |
| Tree v2 (regularised LightGBM) | 0.4543 (0.4307-0.4777) | 0.4619 | 0.3839 | 0.474 | 1.00 |
| Tree v1 (LightGBM) | 0.3929 (0.3685-0.4154) | 0.3995 | 0.3116 | 0.437 | 0.90 |
| Best simple rule (counterparties today) | 0.0270 (0.0176-0.0389) | | | | |

- At 100 alerts a day the best possible recall is 12.3% (200 alerts over 2 days against 1,629 positives). The GNN and tree v2 reach it; tree v1 reaches 11.0%.
- Paired difference in PR-AUC over the same 200 re-draws: GNN minus tree v2 = +0.0814 (0.0644 to 0.1034); GNN minus tree v1 = +0.1429 (0.1238 to 0.1642); tree v2 minus tree v1 = +0.0615 (0.0470 to 0.0745). Wording such as "clearly higher" waits for Zayyan's approval of the wording rule (docs/day18_checklist.md).

## Limits measured on the same days (docs/model_card_v2.md)

- All three models find 0 of 651 positives whose laundering has no named shape ("unlisted") at 100 alerts a day.
- All three find almost none of the laundering paid by cheque, credit card, cash or Bitcoin: 0 of 208 (GNN) and 1 of 208 (tree v2) even at 1,000 alerts a day. What they catch is mostly ACH laundering in the named shapes.
- The data come from a simulator: the payment-type habits and the hub accounts belong to it, not to real banks.

## Engineering facts (measured)

- Leakage controls: temporal split saved with checksums; the test days are locked in code and every opening is logged (docs/test_unlock_log.md, 0 entries); every validation read is logged (30 so far, docs/validation_use_log.md); tests with deliberately planted bugs for each module (for example 22 of 22 caught for the comparison code). "Found no sign of leakage" in these checks, which is not proof that there is none.
- Shuffled-label checks: tree v2 0.0034-0.0036 with scrambled labels (docs/tree_v2_definition.md). The frozen GNN's first shuffled run scored 0.0077 against a 0.0073 line; a diagnosis found the line inside the noise of the check (docs/gnn_ablations.md). Report both, not only the pass.
- GPU: the frozen GNN trains in 294 MiB peak (sampled) or 5,019 MiB peak (full graph) on an 8 GB laptop card (docs/gnn_profile.md).
- Tests: 507 passed in the last full run with PyTorch (2026-12-21).
