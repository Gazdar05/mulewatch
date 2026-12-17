# Preprocessing plan

Status: PLAN written 2026-12-16 (decided by Zayyan). Days 3 to 6 are done; the later feature steps and the models are not implemented yet. Numbers are measured in notebooks/02_eda_hi_small.ipynb; anything not measured is marked GUESS.

## The rule

**Steps that learn nothing from the data may happen before the split. Steps that learn from data (scaling, resampling, per-currency percentiles, encoders) are fitted on the TRAIN split only, after Day 4.** Validation and test are only transformed with what TRAIN taught. One exception, decided on Day 4: the alert threshold is chosen on VALIDATION, then frozen. It is never chosen on test.

## Why there is a rule

The test period stands in for "the future". If a step looks at the test rows to decide how to treat them (for example, computing an average over all rows to centre the data), the model gets a peek at the future and its test score becomes too good to trust. This is called leakage. A step that applies a fixed formula, or only sorts and defines things, learns nothing, so it cannot leak.

## Two kinds of steps

| Kind | What it does | Examples here | Allowed |
|---|---|---|---|
| Learns nothing | Applies a fixed rule that does not depend on the values in any split | Sorting by time; defining the account key; a log of an amount | Before the split |
| Learns from data | Works out numbers (a mean, a spread, a list of categories, a percentile, a class balance) from the rows it sees | Currency rates; scaling; resampling; per-currency percentiles; one-hot encoders | After the split, fitted on TRAIN only; validation and test are only transformed |
| Tuned, not fitted | Picks a setting by comparing scores | Model settings; the alert threshold for F1 | On VALIDATION only, then frozen for the test |

## The plan

| Finding | Fix | When | Day | Why (plain words) |
|---|---|---|---|---|
| Laundering is rare (about 1 in 981) | Class weights in the model (e.g. XGBoost scale_pos_weight), or fewer normal rows in TRAIN only. Never rebalance validation or test | after split | 9 | Without help a model can score well by always saying "normal"; weighting makes a missed laundering row cost more, and validation and test must keep the real mix so alert counts stay honest. |
| ACH holds 86.6% of laundering | Not a cleaning step. Report results inside ACH only, and train once with payment format hidden | after split | 10 | This is a property of the data, not an error, so we measure how much the model leans on it instead of removing it. |
| Lopsided time, last 8 days sparse | DONE on Day 4: train Sep 1-6, validation Sep 7-8, test Sep 9-10; Sep 11-18 is a separate stress part (docs/split_definition.md) | the split itself | 4 (done) | The last 8 days hold only 1,108 rows, so equal calendar days would give an odd test set; the split has to fit the shape of the data. |
| 15 hub accounts at bank 070 | Keep them (they are part of the network). Compare scores with and without them; logs for the GNN only | evaluation, GNN | 10, 12 | They are real parts of the money network, so deleting them would break flows; the comparison shows whether they drive the results. |
| 38% of laundering rows in no listed pattern | Still labelled laundering; report as a separate "unlisted" group | labelling | 3 | Dropping them would silently remove 1,968 positives, so we keep them and report them as their own group. |
| 15 currencies | DONE on Day 6: convert to US dollars with rates learned from TRAIN only (docs/feature_definition.md) | after split | 6 (done) | Rates are worked out from rows, so they count as learned, even though they hardly move. Largest error on validation: 0.0095% for transfers above $100. |
| 9 duplicates, unsorted file, 8 ids under two banks | Decide drop-or-keep for duplicates; always sort by ts then row_id; account key = (bank, account id) and duplicates kept (decided 2026-12-16) | before split | 3 | These are definitions and fixed rules, not things learned; the 9 surplus duplicate rows are all label 0, so keeping or dropping them is unlikely to matter much (GUESS until tested). |
| Missing values | None found, nothing to do | n/a | done | The notebook counts 0 empty cells in the 11 raw columns. |
| Categorical columns (payment format, currency) | Trees take them directly; the GNN needs one-hot or embeddings | after split | 9, 12 | An encoder learns its list of categories from data, so it is fitted on TRAIN (here there are only 7 formats and 15 currencies, so the risk is small, but we follow the rule). |
| Huge amounts, heavy tail | Log transform and scaling, for the GNN only; scaling fitted on TRAIN | after split | 12 | A tree only looks at order, so a log doesn't change its splits. The GNN needs both. |

## Preprocessing schedule, Days 5 to 12 (one page)

"Learns" means the step works out numbers from data. Every learning step uses the **TRAIN rows only** (Sep 1-6); validation and test are only transformed. A warning mark means a leak risk or a decision for Zayyan. Numbers are counts measured on Day 4 (train rows only unless said otherwise).

| Day | Step | What it learns | Notes |
|---|---|---|---|
| 5 (done) | Metrics (PR-AUC, F1, precision/recall at 100 alerts a day) and simple rule scores | Which payment format is riskiest: ACH (from TRAIN) | Scored on validation only. Each rule's F1 cut-off is chosen on validation. See docs/metrics_definition.md. |
| 6 | Sort by time, then row_id | Nothing | Fixed rule. |
| 6 (done) | Currency: convert to US dollars | 14 rates (TRAIN) | Decided by Zayyan. Every currency trades directly with the dollar in TRAIN. Correction: the earlier "9 of 172 currency pairs never occur in train" counted only transfers above 100. Counting all sizes, TRAIN has 193 pairs and 6 more first appear in validation. |
| 6 (done) | Payment types and new partners | Nothing | Moved here from later days. No Reinvestment count: it appears only on Sep 1 and would reveal the date. |
| 6 (done) | History on an equal footing: today, and the 2 days before, kept separate | Nothing | Decided by Zayyan. "Transfers so far" would grow with the date and act like a clock. Sep 1-2 lack a full history, so models don't learn from them (743,890 rows and 2,843 positives remain). |
| 6-8 | Features at day D use only transfers up to the end of day D | Nothing | **Leak risk**: tested by deleting later rows and checking the feature does not change. |
| 6-8 | **Missing step:** never use date, day number, account id or bank id as inputs | Nothing | **Leak risk.** Date would be a clock. 24,938 of the 30,528 banks appear with fewer than 10 sent transfers in train, so a bank id would be memorised. Day 7 (done): bank size as 4 bins (1-9, 10-99, 100-999, 1,000+ accounts) counted on Sep 1-2 only, a counting window, not training rows. Exact sizes are not used: 215 banks have a size no other bank has. Day 8 (done): four network-shape columns that only count; nothing is fitted. A "how busy are my partners" column was not built, because it would carry the hub tag in through the neighbours. |
| 7 (done) | Speed, bursts and bank size: best matched amount (same day and 3 days) and its gap, busiest 60 minutes, median gap, bank size bin | Bank sizes (Sep 1-2 counting window, TRAIN) | Decided by Zayyan. Undefined values (no receipt before a send, fewer than 2 transfers, a bank unseen on Sep 1-2) stay empty, counts stay true zeros. The GNN gets a fill value and a yes/no flag on Day 12. Hour of day was left out: the time zone is unverified. |
| 9 | Payment format and currency as categories | The list of categories (TRAIN) | Unseen values go to "other". Reinvestment and Wire have 0 laundering in train, and Reinvestment appears only on Sep 1: a simulator quirk, so report results with format hidden (Day 10). |
| 9 | Class weights (not resampling, no SMOTE) | The positive-to-normal ratio (TRAIN) | Account-days: 382:1 covers all 6 training days (1,530,408 to 4,003); 261:1 covers Sep 3-6, the rows we learn from (741,047 to 2,843). **Day 9 class weights use 261:1.** Day 9 result (2026-12-17): with the hubs left out of learning (option 2d-H2), the weight is counted on the rows being fitted: 264.65 on Sep 3-6 (741,030 to 2,800), 261.37 on the Sep 3-5 holdout. Transfers: about 1,283 to 1 among train transfers (3,246,391 to 2,530). Use the matching ratio for each model. |
| 9 | Model settings | Best settings | Chosen on VALIDATION. |
| 10 | Alert threshold for minority F1 | One cut-off score | **Changed on Day 4:** chosen on VALIDATION, because scores on rows the model learned from are too confident. The top-100-a-day alert budget needs no threshold. |
| 10 | Results by format, hub, pattern, test-day and continuing vs other | Nothing | Validation only until Day 18. |
| 12 | GNN logs, scaling, one-hot columns, and filling empty values with a yes/no flag | Mean, spread, categories (TRAIN) | Fitted once on train rows; the daily growing graph only reads edges up to the scored day. Trees need none of this. |

Missing values: none (0 empty cells). Rare categories: only 7 formats and 15 currencies, so the "other" bucket is a safety net, not a real issue. High-cardinality ids (bank 30,528 values, account 515,088): never inputs; use counts.

## SMOTE (synthetic oversampling): not used by default

SMOTE invents extra rare-class rows by blending existing ones. We do not plan to use it, for three reasons:

1. **Invented rows have no neighbours.** Our signal is who pays whom. A blended row is not connected to anyone, so it carries no network shape, and the model cannot learn a shape from it.
2. **Class weights are simpler.** For tree models, giving the rare class more weight is the usual alternative and often works about as well. That is a common experience, not something measured on this data (GUESS until we test it).
3. **It distorts scores.** We rank accounts by risk score. Adding invented positives shifts the scores, so they stop reflecting how often laundering really happens.

If SMOTE is ever tried, it is a single comparison run on TRAIN only, and only if Zayyan asks. Validation and test are never resampled.

## Open questions (Zayyan decides; nothing is assumed)

- Decided 2026-12-16 (Day 3): account key = (bank, account id); the 9 duplicates are kept. See docs/label_definition.md.
- Decided 2026-12-17 (Day 6): US dollars with TRAIN rates; today plus the 2 days before; Sep 1-2 not learned from. See docs/feature_definition.md.
- Decided 2026-12-16 (Day 4): the split and the sparse days (docs/split_definition.md).
- Decided 2026-12-17 (Day 9): learning from Sep 1-2 as well is NOT tested. The Day 6 decision excludes them, the 3-day columns are empty on those days, and the test would cost another validation try.
- Whether any SMOTE comparison is wanted (not planned).
