# Model card v1: MuleWatch tree model (Day 10, 2026-12-18)

**Evaluated on a public synthetic benchmark (IBM AMLworld HI-Small), on the validation days only.** These results say nothing about real bank data. The model is not production-ready and must not be used for real decisions about people or accounts.

Sources:
- decisions and rules: [docs/model_definition.md](model_definition.md);
- numbers: [docs/results/](results/), with the readable table in [docs/results/summary.md](results/summary.md);
- every read of validation: [docs/validation_use_log.md](validation_use_log.md).

## What it is

| | |
|---|---|
| Model | LightGBM 4.7.0 (MIT licence), binary objective, 15 leaves per tree, at least 200 rows per leaf, 922 rounds, learning rate 0.05 |
| Output | One score per account per day. Higher means more suspicious |
| Unit | An account-day. It is positive if the account sent or received a laundering transfer that day ("detect today"; docs/label_definition.md) |
| Inputs | The 40 approved columns in `features.FEATURES`: activity, payment types, US-dollar amounts, the 2 days before, new partners, matched amounts, bursts, bank-size bin, network shape (docs/feature_definition.md). Never account id, bank id, date, hub tag, pattern type or label |
| Learned from | TRAIN Sep 3-6, 2022 (synthetic dates), without the 15 hub accounts: 743,830 account-days, 2,800 positive. Class weight 264.65 = negatives ÷ positives |
| Frozen | Model file `models/tree_day9.txt` (not in git), sha256 `389df7b19d875445…`; F1 cut-off **0.9801**; the 40 columns. See docs/model_manifest.json |
| Reproducible | Seed 0 and deterministic mode. Two runs gave identical scores (checksum `d65446dd…`), and the notebook re-fits and gets them again |

## Intended use

Research and learning: comparing a hand-made-feature tree model with simple rules (Day 5) and, on Day 18, with a graph neural network on the same split, labels and test window.

Out of scope: real customers, real transactions, automated decisions, or any claim about real banks.

## How it was chosen

1. **Training-only check:** fit Sep 3-5 and score Sep 6. This set the number of rounds and allowed a minimum leaf of 50.
2. **Freeze:** the plan was frozen and committed.
3. **Four tries** on validation.
4. **Pick:** a rule written in advance picked 15 leaves with a minimum leaf of 200 (validation PR-AUC 0.393).

No setting was chosen after that.

## Results on validation (Sep 7-8, 450,244 account-days, 1,629 positive)

| View | PR-AUC (95% range) | At 100 alerts a day: precision, recall / ceiling |
|---|---|---|
| All | **0.3929** (0.3685-0.4154) | 0.90, 11.05% / 12.28% |
| Without the 15 hubs | 0.3995 (0.3713-0.4256) | 0.90, 11.24% / 12.48% |
| Sep 7 | 0.4201 | 0.91, 11.83% / 13.00% |
| Sep 8 | 0.3691 | 0.89, 10.35% / 11.63% |
| New accounts (never positive on Sep 3-6) | 0.3116 (0.2855-0.3363) | 0.78, 11.74% / 15.05% |
| Best simple rule (Day 5, counterparties today) | 0.0270 (0.0176-0.0389) | 2.2% / 12.3% |

- **Alert budgets** (all accounts):

  | Alerts a day | Precision | Recall | Ceiling |
  |---|---|---|---|
  | 50 | 0.95 | 5.83% | 6.14% |
  | 200 | 0.82 | 20.14% | 24.55% |
  | 1,000 | 0.35 | 42.81% | 100% |
  | 5,000 | 0.11 | 68.14% | 100% |

  The full curve, with and without hubs, per day and for new against known accounts, is in docs/results/budget_curve.csv.
- **F1 is 0.437** at the frozen cut-off 0.9801, which flags 1,051 account-days. The cut-off was chosen on these same days, so this F1 is slightly flattering.
- **New against known positives at 100 a day:** 8.65% of the 1,329 new positives are found, against 21.67% of the 300 known ones.

## Which laundering it finds (at 100 alerts a day; at 1,000 in brackets)

| Pattern type | Positives | Found |
|---|---|---|
| CYCLE | 101 | 28.7% (79.2%) |
| RANDOM | 56 | 28.6% (66.8%) |
| FAN-IN | 87 | 20.7% (74.7%) |
| SCATTER-GATHER | 170 | 20.0% (75.3%) |
| STACK | 281 | 15.7% (63.3%) |
| GATHER-SCATTER | 128 | 14.8% (63.3%) |
| BIPARTITE | 97 | 13.4% (54.6%) |
| FAN-OUT | 93 | 9.7% (59.1%) |
| **Unlisted** (no listed pattern) | 651 | **0% (7.8%)** |

- An account-day touching two types counts under both: 1,664 (account-day, type) pairs for 1,629 positives.
- **By payment format of the laundering transfer:** ACH 12.5% (48.3%). **Cheque, Credit Card, Cash and Bitcoin: 0% (0%).** Together that is 208 (account-day, format) pairs.

## What it relies on

- **Gain:** `max_usd_ach` (largest ACH transfer of the day) 61.9%, `new_partner_share` 11.1%, `ach_share` 5.3%, `median_gap_minutes` 4.7%.
- **Per-row contributions** (TreeSHAP, every row, no sampling) are more spread out. On validation: `new_partner_share` 11.4%, `max_usd_ach` 10.1%, `ach_share` 7.2%, `median_gap_minutes` 5.5%, `max_usd_out` 5.5%. `cycles3_3d` is never used.
- **Why ACH:** on TRAIN Sep 3-6, every one of the 1,048 listed laundering transfers is ACH, against 12.7% of all transfers. This is a habit of the simulator's listed patterns.
- **Without the 5 ACH columns** (ablation G), validation PR-AUC falls to 0.2915 (0.2651-0.3181), wholly below the full model's range. It does not fall to the floor, partly because totals such as `out_count` and `usd_out` still include ACH transfers. On the TRAIN holdout (fit Sep 3-5, score Sep 6) the same ablation gives 0.0900 (new accounts 0.0643).

## Checks against leakage and memorisation (TRAIN-only unless stated)

| Check | Result |
|---|---|
| Shuffled labels (5 seeds; fit Sep 3-5, score Sep 6) | PR-AUC 0.0026-0.0043, against a base rate of 0.0037. The stop line was 0.0073: **no sign of label leakage** in the fit and score path |
| Exact lookup (copy the label of an identical earlier row) | 0.0037 (guessing). Only 3.8% of Sep 6 rows have an identical Sep 3-5 row; none of their 3 positives scores above 0 |
| New accounts only | 0.27 on the Sep 6 holdout, 0.31 on validation. Most of the score is not recognising known accounts |
| Depth-3 tree (8 leaves) | 0.270 on Sep 6, against 0.348 for the full setting: a very simple tree gets most of the way |
| Day D columns only (26, no look-back) | 0.327 on Sep 6 |
| Without the new-partner columns | 0.274 on Sep 6 |
| Planted leakage bugs (these, not the two checks above, cover look-ahead in the columns) | Six planted bugs in Days 9-10 were each caught by a test: the weight from outside rows (2 variants), a validation row in the fit, a Sep 7 row in the learning rows, the report reading other days, and the report counting negatives |

## Known limits

1. **Synthetic data only.** The patterns, the ACH habit and the "hubs" are properties of a public simulator, not of real banks.
2. **It misses all unlisted laundering at the budgets that matter** (0 of 651 at 100 a day; 7.8% at 1,000). It also misses every laundering transfer made by Cheque, Credit Card, Cash or Bitcoin, even at 1,000 a day.
3. **It leans on ACH.** A detector tuned to this simulator's habit may fail wherever launderers use other payment types.
4. **The learning setup is numerically fragile.**
   - With the weight of about 265 and no regularisation, some fits produce exploding scores. Learning from Sep 5 alone gave 11,005 Sep 6 rows a raw score above 30, up to about 2.4 million, and PR-AUC 0.024. The 63-leaf validation tries had the same problem.
   - The frozen model is not affected (largest raw score on validation 18.7; no ties at 1.0).
   - Because some fits explode and others don't, the TRAIN holdout ranks column groups differently from validation. So no column was kept or dropped on the evidence so far.
   - The Day 9 guess (weekend days) is **not supported** by the calendar check. Fixing the fragility would need a new approved plan.
5. **The number of rounds (922) was set on a 3-day fit and used unchanged for the 4-day fit.** This was fixed before the run, and is documented but not tested.
6. **Validation only, two days, 1,629 positives.** The test (Sep 9-10) and stress (Sep 11-18) days are locked until Day 18. All numbers here may be optimistic: the settings, the cut-off and four tries all used validation.
7. **Not comparable with published AMLworld results.** Published results on this data (for example the Multi-GNN papers) classify transactions and report F1 on transactions. MuleWatch scores account-days on its own time split and label rule, so the numbers measure different things and must not be ranked against each other.
8. **The data licence** (CDLA-Sharing-1.0) applies to anything derived from the data. Its text has not been read yet. *(Update 2026-12-21: read; see docs/data_card.md.)*

## Next

- Day 18: one opening of the test days, together with the GNN, on the same split, labels and metrics.
- Open choices for Zayyan before then: regularisation for the fragility (needs a new plan), and how keep-or-drop decisions should be made.
