# The Day 9 tree model: decisions and rules fixed in advance

Approved by Zayyan on 2026-12-17: 1a, 1c, 2a, 2b-i, 2c, 2d-H2, 3a (with min leaf {50, 200}), 4, 5 A-F, 6, 7, 8 with M2, and 9 skipped. Code: src/mulewatch/model.py and scripts/train_tree.py. Results: [docs/results/](results/).

This file was written **before** any TRAIN-holdout comparison or validation try was run. The rules below decide everything, so no later number can quietly change how a choice is made. When a section says "filled in after", its numbers come from the runs and were added afterwards.

## What is fixed

| Choice | Value | Why |
|---|---|---|
| Model | LightGBM 4.7.0 (MIT licence), the `binary` objective | Fast on a CPU, keeps empty values apart, can export to ONNX later |
| Inputs | Only the 40 columns in `features.FEATURES` | `model.check_columns` refuses ids, days, labels, tags and anything unapproved |
| Learning rows | TRAIN Sep 3-6 **without the 15 hubs** (option 2d-H2) | In TRAIN, 43 of 60 hub-days are positive, and hub counts are far outside every other account. For example, the smallest hub `out_count` is 279 and the largest non-hub value is 33. A tree would learn "is a hub". The hubs are still scored and reported |
| Class weight | negatives ÷ positives **of the rows being fitted** (option 1c) | 741,030 / 2,800 = 264.65 on Sep 3-6 without hubs, close to the planned 261 (which counted the hubs too). On the Sep 3-5 holdout it is counted on Sep 3-5 only. `model.class_weight` refuses rows outside Sep 3-6 |
| Leaf size (the memorisation guard) | at least 50 rows per leaf (option 2b-i) | An account has at most 4 rows in Sep 3-6. So a 50-row leaf holds at least 13 accounts, and a 200-row leaf at least 50. A leaf can never be one account |
| Learning rate | 0.05 | Fixed, not tuned |
| Reproducibility | seed 0, `deterministic=True`, `force_row_wise=True`, 8 threads, no row or column sampling | Two runs must give the same score checksum |
| No SMOTE, no rounding, no dropped columns | | Not approved |

## Order of work (Zayyan's change 3)

1. **TRAIN holdout** (Sep 3-5 fit, Sep 6 check, no validation rows):
   - Fit every combination of leaves {15, 63} and min leaf {50, 200, 1000}.
   - Each fit stops when Sep 6 stops improving (at most 3,000 rounds; stop after 100 rounds without gain). The best round is that setting's frozen number of rounds.
   - 1000 is included only so the fallback in rule H already has its rounds. It is a TRAIN-only cost.
2. **Freeze.** `scripts/train_tree.py freeze` applies rule H to the holdout table and writes `docs/model_plan.json`. It refuses to run twice.
3. **Validation tries.** The 4 settings of the frozen grid are fitted on Sep 3-6 with their frozen rounds and scored on Sep 7-8. Every try goes to `docs/results/tuning_log.csv`.
4. **Pick** by rule P, then the final model, the F1 cut-off and the ablations.

## Rule H: min leaf 50 or 200 (decided on TRAIN evidence only)

On Sep 6:
- **new-only PR-AUC** removes every row of a *known* account, meaning one that was positive on Sep 3-5;
- **inflation** = PR-AUC on all Sep 6 rows minus the new-only PR-AUC. It measures how much of the score comes from accounts the model has already seen as positive.

**Rule:** min leaf 50 is allowed only if, for **both** leaf counts (15 and 63), its inflation is at most the inflation at min leaf 200 plus 10% of that value's size (1.10 times it when it is positive; the size is used so a negative value works too). Code: `model.rule_h`.
- If it is allowed, the validation grid is leaves {15, 63} × min leaf {50, 200}.
- If not, the grid is leaves {15, 63} × min leaf {200, 1000}.

The 10% margin is a judgement made before the numbers: a smaller leaf may lean a little more on known accounts, not more than that.

## Rule P: picking one of the 4 validation tries

- **Best** is the highest pooled PR-AUC on Sep 7-8 with the hubs (the Day 5 headline).
- Then go through the tries from simplest to most complex: leaves 15 with the larger min leaf, leaves 15 with the smaller min leaf, leaves 63 with the larger min leaf, leaves 63 with the smaller min leaf.
- Pick the **first** try whose PR-AUC is at least the lower end of the best try's 95% range (200 bootstrap draws over accounts, the Day 5 method). Code: `model.rule_p`.

Reason: with 1,629 validation positives, tries inside each other's range cannot be told apart, and the simpler model is less likely to have fitted noise.

## The final model, cut-off and checks

- **Final model:** the picked setting, fitted on Sep 3-6 (no hubs) with its frozen rounds. It is fitted twice, and the two score checksums must match.
- **Where it lives:**
  - the model file goes to `models/` (gitignored);
  - its checksum, the score checksum, rounds, weight, columns and cut-off go to `docs/model_manifest.json`.
- **F1 cut-off:** chosen on pooled validation for the final model only, then frozen for the test (Day 4 decision).
- **Alert budgets:** precision, recall and the ceiling are reported at 50, 100 and 200 alerts a day.
- **The number of rounds is not rescaled:** the final fit uses 4 days, the holdout used 3, and the frozen rounds are used as they are.

## Ablations (option 5)

Same frozen setting and rounds, no retuning:

| Run | Columns | Count |
|---|---|---|
| A | all | 40 |
| B | without the 4 Day 8 columns | 36 |
| C | without `in_partners_3d` | 39 |
| D | the Day 6 columns only | 30 |
| E | without the 6 Day 7 columns | 34 |
| F | without the 11 money columns (`usd_out`, `usd_in`, `max_usd_out`, `max_usd_in`, `max_usd_ach`, `max_match`, `total_match`, `prev_usd_out`, `prev_usd_in`, `best_match_today`, `best_match_3d`) | 29 |

- Each run is measured twice: on the TRAIN holdout (Sep 3-5 to Sep 6) and on validation.
- **Only the TRAIN holdout numbers may support a keep or drop decision** (Day 8 decision). The validation numbers are reported only.

## Reporting (options 2c and 6)

Every validation result is shown:
- with and without the hubs, and per day;
- by listed against unlisted, and continuing against other;
- by **new accounts** (never positive on Sep 3-6) against **known accounts**.

It is always compared with the Day 5 floor: 0.0270 with hubs and 0.0255 without. "Clearly better" means above 0.0389 and 0.0290, the upper ends of the rules' 95% ranges.

## Not done, by decision

- **Learning from Sep 1-2 as well** (preprocessing_plan item, option 9): skipped. The Day 6 decision excludes Sep 1-2 from learning, the 3-day columns are empty on those days, and the test would spend another validation try.
- **MLflow** (option 8, M2): moved to Phase 4, next to the model registry. `docs/results/tuning_log.csv` is imported into MLflow then.

## Disclosed before the rules were written

A timing run showed one TRAIN-only number before this file existed: leaves 63, min leaf 50, stopped on Sep 6 at round 151, Sep 6 PR-AUC 0.271 (no hubs). That is about ten times the best single feature, so the known-against-new split is the first thing to check. It compares no settings, so it cannot decide rule H.

## TRAIN holdout results and the frozen plan (filled in after the holdout run)

From `scripts/train_tree.py holdout`. The table is saved in [docs/results/holdout.csv](results/holdout.csv).
- **Fitting rows:** Sep 3-5, no hubs: 519,229 rows, 1,979 positives, weight 261.37.
- **Check day:** Sep 6, no hubs: 224,601 rows and 821 positives, of which 141 are known (positive on Sep 3-5) and 680 are new.

| Leaves / min leaf | Best round | PR-AUC, all Sep 6 | New accounts only | Inflation | Top 100: known found | Top 100: new found |
|---|---|---|---|---|---|---|
| 15 / 50 | 647 | 0.2525 | 0.1841 | +0.0684 | 17.9 of 141 | 31.1 of 680 |
| 15 / 200 | 922 | 0.3484 | 0.2673 | +0.0811 | 38.0 | 56.0 |
| 15 / 1000 | 654 | 0.3569 | 0.2762 | +0.0807 | 40.0 | 56.0 |
| 63 / 50 | 151 | 0.2710 | 0.1976 | +0.0733 | 32.0 | 52.0 |
| 63 / 200 | 1140 | 0.3227 | 0.2427 | +0.0800 | 44.0 | 56.0 |
| 63 / 1000 | 276 | 0.3561 | 0.2763 | +0.0798 | 43.0 | 54.0 |

- **Rule H result:** min leaf 50 is **allowed**. Its inflation is *lower* than at 200, for leaves 15 (0.0684 against 0.0811) and 63 (0.0733 against 0.0800). The frozen grid is leaves {15, 63} × min leaf {50, 200}, with rounds 922 (15/200), 647 (15/50), 1140 (63/200) and 151 (63/50). See [docs/model_plan.json](model_plan.json).
- **What the holdout says about memorisation:** accounts already seen as positive add about 0.07-0.08 of PR-AUC on Sep 6. The model still scores 0.18-0.28 on accounts never positive before, about 60-90 times the Sep 6 guessing rate of 0.0030 for new accounts. So most of its strength is not recognising known accounts.
- **Caution 1, optimism:** Sep 6 chose each setting's number of rounds and is also the day being scored, so these numbers are somewhat optimistic. They only compare settings with each other.
- **Caution 2, the scale:** the best single feature scored about 0.025. A combined tree at about 0.3 is far higher. Day 10 must look at what the tree relies on (feature importance, per pattern) before anyone trusts it.
