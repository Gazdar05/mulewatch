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

## Validation tries (filled in after; rule P)

From `scripts/train_tree.py tries`, saved in [docs/results/tuning_log.csv](results/tuning_log.csv). All four are fitted on Sep 3-6 without hubs (weight 264.65) and scored on Sep 7-8.

| Try (leaves / min leaf) | Rounds | PR-AUC with hubs (95% range) | Without hubs | New accounts, no hubs | Recall at 100 a day |
|---|---|---|---|---|---|
| 15 / 200 | 922 | **0.3929** (0.3685-0.4154) | 0.3995 | 0.3116 | 11.05% |
| 15 / 50 | 647 | 0.3646 (0.3371-0.3912) | 0.3707 | 0.2854 | 10.62% |
| 63 / 200 | 1140 | 0.1446 (0.1307-0.1600) | 0.1470 | 0.1039 | 1.26% |
| 63 / 50 | 151 | 0.2300 (0.2110-0.2482) | 0.2338 | 0.1759 | 0.25% |

- **Rule P:** the best try is 15 / 200, and it is also the simplest, so it is picked.
- **Why the 63-leaf tries are odd:**
  - In the 63 / 50 try, 300 validation rows get an exploding score (raw score up to 15,436). Their probability rounds to exactly 1.0 and they tie at the top, but only 6 of the 300 are positive. They fill the top-100 list, which is why recall at 100 is tiny although the PR-AUC is 0.23.
  - The likely cause is leaf values that blow up when leaves are many and the weight is large, because no regularisation was set; none was approved.
  - The picked model is not affected: its largest raw score is 18.7, and no score reaches 1.0.
  - Nothing was changed after seeing this, because that would be tuning on validation. It is open item 3 below.

## The final model on validation, Sep 7-8 (filled in after)

- **Final model:** leaves 15, min leaf 200, 922 rounds, fitted on Sep 3-6 without hubs (743,830 rows, 2,800 positives).
- **Reproducibility:** two runs gave the same score checksum, `d65446dda0dcf5f5…`. The model file is in `models/tree_day9.txt` (gitignored), sha256 `389df7b19d875445…`. See [docs/model_manifest.json](model_manifest.json).
- **Results:** saved in [docs/results/results.csv](results/results.csv) as run "tree 15/200 (all 40)".

| View | Positives | PR-AUC (95% range) | F1 | Recall at 50 / 100 / 200 a day | Ceiling at 50 / 100 / 200 |
|---|---|---|---|---|---|
| All (headline) | 1,629 | **0.3929** (0.3685-0.4154) | 0.437 | 5.83% / 11.05% / 20.14% | 6.14% / 12.28% / 24.55% |
| Sep 7 | 769 | 0.4201 | 0.466 | 6.11% / 11.83% / 21.98% | 6.50% / 13.00% / 26.01% |
| Sep 8 | 860 | 0.3691 | 0.411 | 5.58% / 10.35% / 18.49% | 5.81% / 11.63% / 23.26% |
| No hubs | 1,602 | 0.3995 (0.3713-0.4256) | 0.442 | 5.93% / 11.24% / 20.47% | 6.24% / 12.48% / 24.97% |
| New accounts (with or without hubs; all 15 hubs are known) | 1,329 | 0.3116 (0.2855-0.3363) | 0.367 | 6.62% / 11.74% / 21.07% | 7.52% / 15.05% / 30.10% |

| Group of positives | Positives | Found at 50 / 100 / 200 a day |
|---|---|---|
| Listed | 978 | 9.71% / 18.40% / 33.54% |
| **Unlisted** | 651 | **0 / 0 / 0** |
| Continuing (began before Sep 7) | 603 | 11.61% / 20.40% / 37.98% |
| Other | 1,026 | 2.44% / 5.56% / 9.65% |
| Known accounts (positive on Sep 3-6) | 300 | 13.33% / 21.67% / 44.67% |
| New accounts | 1,329 | 4.14% / 8.65% / 14.60% |

What this means:
- **Against the Day 5 floor** (0.0270 with hubs, 0.0255 without), the tree is far above.
  - With hubs, the lower end of its 95% range, 0.3685, is above 0.0389. Without hubs, the lower end, 0.3713, is above 0.0290. So it is "clearly better" by the Day 5 rule.
  - This is measured on validation of a public synthetic benchmark, not on real bank data.
- **The alert budget:**
  - At 100 alerts a day, 180 of the 200 alerts are positive (precision 0.90), which is 90% of the ceiling.
  - At 50 a day: 95 of 100 alerts, 95% of the ceiling. At 200 a day: 328 of 400 alerts, 82% of the ceiling.
- **The F1 cut-off is 0.9801.** It flags 1,051 account-days and gives F1 0.437. Because it was chosen on these same days, this F1 is slightly flattering. The cut-off is now frozen for the test.
- **Unlisted positives: none found at any budget.** The tree finds the listed, pattern-shaped laundering and none of the 651 unlisted positives. The pattern file lists 978 of the 1,629, so 40% of the positives are invisible to this model at these budgets.
- **New against known:**
  - Known accounts are found more often: 21.7% against 8.7% at 100 a day.
  - On new accounts alone, PR-AUC is still 0.312. Memorisation adds to the score but does not explain it.
- **The hubs** never enter the top lists: the hits are the same with and without them.

## Ablations (filled in after)

From `scripts/train_tree.py ablations`, saved in [docs/results/ablations.csv](results/ablations.csv). All use the same setting (15 / 200, 922 rounds) and no retuning. The holdout fits Sep 3-5 and scores Sep 6, TRAIN only; validation fits Sep 3-6 and scores Sep 7-8.

| Run | Columns | Holdout PR-AUC: all / new | Validation PR-AUC (95% range) | Validation, new accounts, no hubs |
|---|---|---|---|---|
| A all 40 | 40 | 0.3484 / 0.2673 | 0.3929 (0.3685-0.4154) | 0.3116 |
| B without Day 8 | 36 | 0.2017 / 0.1423 | 0.4200 (0.3959-0.4457) | 0.3434 |
| C without `in_partners_3d` | 39 | 0.3627 / 0.2882 | 0.4022 (0.3762-0.4264) | 0.3280 |
| D Day 6 only | 30 | 0.0453 / 0.0292 | 0.4166 (0.3896-0.4428) | 0.3441 |
| E without Day 7 | 34 | 0.0744 / 0.0443 | 0.3556 (0.3292-0.3883) | 0.2763 |
| F without money columns | 29 | 0.2589 / 0.1854 | 0.3246 (0.2985-0.3501) | 0.2402 |

What each run answers, and what it says:
- **Day 8 columns (B), `in_partners_3d` (C) and Days 7-8 together (D):** on validation, all 40 columns are *not* better than these smaller sets; the 95% ranges overlap. On the TRAIN holdout the order is the opposite: all 40 is far better than B or D.
- **Day 7 columns (E):** removing them lowers the score on both, 0.356 against 0.393 on validation, but the ranges overlap.
- **Money columns (F):** removing them lowers the validation score to 0.325. Its range (up to 0.3501) lies below A's range (from 0.3685). The drop also shows on new accounts (0.240 against 0.312), so these columns help beyond recognising known accounts.
- **Why the two checks disagree (diagnosed in part):**
  - B's holdout fit has 101 Sep 6 rows with an exploding score (raw score up to 538) tied at 1.0, and only 4 of them are positive. That pulls its holdout number down.
  - D has no such rows, yet it is weak on the holdout at every number of rounds: Sep 6 PR-AUC 0.015 at round 25, 0.021 at 200, 0.045 at 922.
  - **Hypothesis, not verified:** the calendar. The holdout learns from two low-volume days (Sep 3-4) and only one normal day (Sep 5). The validation fit learns from two normal days, and Sep 7-8 are the first days whose 2-day history is all normal days.
- **Decision:** the Day 8 rule allows keep or drop decisions only on TRAIN evidence, and this TRAIN holdout is unstable. So **no column is kept or dropped on Day 9.** All 40 stay; Zayyan decides how to settle this.

## Open items for Day 10 (Zayyan decides)

1. **The jump in score.** The tree scores about 0.39 against about 0.025 for the best single feature on TRAIN. Before anyone trusts it, Day 10 should show what the tree relies on: feature importance, scores per pattern type, and per payment format.
2. **Unlisted positives:** none are found. Say this plainly in the model card.
3. **Exploding leaf values** when leaves are many, and probabilities that tie at exactly 1.0. Possible fixes, such as L2 regularisation or scoring with raw scores instead of probabilities, would be new choices and would need approval.
4. **The TRAIN holdout disagrees with validation** on the ablations. How should keep or drop decisions be made now?
5. **The number of rounds was not rescaled** from the 3-day holdout to the 4-day final fit; it was fixed this way before the run.

## Day 10 checks: rules fixed before running (2026-12-18)

Approved by Zayyan: 1a, 2a, 3b, 4b, 5, 6a, 7a, 8, 9, 10, plus additions 11-16.
- **Nothing here retrains the model for a better score.** The frozen model (`models/tree_day9.txt`, sha256 `389df7b1…`), its 40 columns and its F1 cut-off (0.9801) do not change.
- Every check uses the frozen setting: 15 leaves, minimum leaf 200, 922 rounds, weight counted on the fitting rows. The only exception is the depth-3 tree.
- "Holdout" means: fit on Sep 3-5 and score Sep 6, TRAIN only, no hubs.

| Check | What is fitted | Scored on | What it answers |
|---|---|---|---|
| 11. Shuffled labels | Sep 3-5 with the labels randomly reordered, seeds 1-5 | Sep 6 | A model that learned from noise must score like guessing. **Stop rule:** if any seed's PR-AUC is above **twice the Sep 6 base rate** (2 × 821 / 224,601 = 0.0073), something leaks. Stop and tell Zayyan |
| 7a. Calendar | Sep 3 → Sep 4, Sep 3-4 → Sep 5, Sep 3-5 → Sep 6, and Sep 5 alone → Sep 6, each with all 40 columns and with the 30 Day 6 columns | the next day | Is the Day 9 holdout weak because it learns mostly from the quiet weekend (Sep 3-4)? |
| 4b. Without ACH columns | Holdout and Sep 3-6, without `ach_out`, `ach_in`, `ach_share`, `max_usd_ach`, `prev_ach_count` | Sep 6 and validation | How much the score depends on the ACH habit |
| 12a. Without new-partner columns | Holdout, without `new_partners`, `new_partner_share` (38 left) | Sep 6 | The second-strongest column group |
| 12b. Without any look-back column | Holdout, without the 12a columns, the 6 `prev_*` columns, `best_match_3d`, `match_gap_minutes` and the 4 Day 8 columns (26 left) | Sep 6 | Can the tree work from day D alone? |
| 13a. Exact lookup | No model: each Sep 6 row gets the share of positives among Sep 3-5 rows with exactly the same 40 values, or 0 if there is none | Sep 6 | How far copying identical earlier rows gets (pure memory) |
| 13b. Depth-3 tree | Holdout; at most 3 questions deep (8 leaves), minimum leaf 200, rounds stopped on Sep 6 | Sep 6 | Does a much simpler tree do almost as well? |

**On ACH (addition 16):** these 5 are every column computed from ACH transfers alone (checked against the table in docs/feature_definition.md). Totals such as `out_count`, `usd_out` and `partners` count ACH together with every other type, so some ACH information remains without them.

**Reporting views (addition 15):** every budget and the curve rank by **raw score**. For the frozen model this gives the same order as the probabilities, which have 308,264 distinct values on validation and no ties at 1.0. Every result is shown with and without the 15 hubs, per day, and for new against known accounts.

**Validation** is read only for reporting, and every read is listed in [docs/validation_use_log.md](validation_use_log.md).

## Day 10 results (filled in after)

All numbers are in [docs/results/day10_checks.csv](results/day10_checks.csv), [importance.csv](results/importance.csv), [pattern_breakdown.csv](results/pattern_breakdown.csv), [format_breakdown.csv](results/format_breakdown.csv) and [budget_curve.csv](results/budget_curve.csv). The plain-language summary is the [model card](model_card.md).

- **11. Shuffled labels:**
  - Sep 6 PR-AUC 0.0041, 0.0027, 0.0043, 0.0036 and 0.0026 for seeds 1-5, against a base rate of 0.0037. All are below the stop line of 0.0073.
  - **No sign of label leakage in the fit and score path.** (Look-ahead in the columns is covered by the planted-bug tests, not by this check.)
- **7a. Calendar:** the weekend guess is **not supported**.

  | Fit on | Scored | All 40 columns | Day 6 columns only |
  |---|---|---|---|
  | Sep 3 | Sep 4 | 0.359 | 0.363 |
  | Sep 3-4 | Sep 5 | 0.107 | 0.216 |
  | Sep 3-5 | Sep 6 | 0.348 | 0.045 |
  | Sep 5 alone | Sep 6 | 0.024 | 0.024 |

  - Learning from one normal day (Sep 5) is the worst case.
  - Diagnosis: that fit's scores explode. 11,005 Sep 6 rows have a raw score above 30, up to 2,401,281, and 355 of them are positive.
  - Cause: some fits are numerically unstable with a weight of about 265 and no regularisation. Whether a fit explodes depends on its rows, which explains the disagreements better than the calendar.
- **12. Novelty** (Sep 6, all / new):
  - without the 2 new-partner columns: 0.274 / 0.194;
  - without all 14 look-back columns (26 left): 0.327 / 0.243;
  - full setting: 0.348 / 0.267.
- **13. Simple references** (Sep 6):
  - exact lookup: 0.0037, which is guessing; 3.76% of rows matched, 3 of them positive, none scored above 0;
  - depth-3 tree: 0.270 (new 0.173; 786 rounds, stopped on Sep 6).
- **4b. Without ACH columns:** holdout 0.090 / 0.064. Validation 0.2915 (0.2651-0.3181), new accounts without hubs 0.2225.
- **3b. Importance:**
  - gain: `max_usd_ach` 61.9%, `new_partner_share` 11.1%, `ach_share` 5.3%;
  - mean |contribution| on validation: `new_partner_share` 11.4%, `max_usd_ach` 10.1%, `ach_share` 7.2%;
  - `cycles3_3d` is never used.
- **15.** Ranking by raw score gives exactly the probability order for the frozen model (0 ties at 1.0), and reproduces Day 9's 180 hits at 100 a day.
- **14. Open item 5:** the number of rounds was not rescaled from the 3-day holdout to the 4-day fit. This is documented only; the frozen model does not change.
- **6a. Open item 3:** the exploding scores are documented, not fixed. The calendar check shows they are a property of the learning setup, not only of the 63-leaf tries. A fix (for example L2 regularisation or a minimum leaf weight) would need a new approved plan and new validation tries.

### What is frozen after Day 10

| Item | Value |
|---|---|
| Model | `models/tree_day9.txt`, sha256 `389df7b19d875445fcf591473e04d7fa99475da90f83b72a2905f2ae3c7cf943` (docs/model_manifest.json, unchanged since Day 9) |
| Columns | the 40 in `features.FEATURES`, unchanged (feature checksums unchanged) |
| F1 cut-off | 0.9801 (on probabilities; raw-score ranking gives the same order) |
| Split | checksum `671f1102e600301f`; test and stress locked, 0 unlock lines |
