# Preprocessing plan

Status: PLAN written 2026-12-16 (decided by Zayyan). Days 3 to 5 are done; the feature and model steps are not implemented yet. Numbers are measured in notebooks/02_eda_hi_small.ipynb; anything not measured is marked GUESS.

## The rule

**Steps that learn nothing from the data may happen before the split. Steps that learn from data (scaling, resampling, per-currency percentiles, encoders) are fitted on the TRAIN split only, after Day 4.** Validation and test are only transformed with what TRAIN taught. One exception, decided on Day 4: the alert threshold is chosen on VALIDATION, then frozen. It is never chosen on test.

## Why there is a rule

The test period stands in for "the future". If a step looks at the test rows to decide how to treat them (for example, computing an average over all rows to centre the data), the model gets a peek at the future and its test score becomes too good to trust. This is called leakage. A step that applies a fixed formula, or only sorts and defines things, learns nothing, so it cannot leak.

## Two kinds of steps

| Kind | What it does | Examples here | Allowed |
|---|---|---|---|
| Learns nothing | Applies a fixed rule that does not depend on the values in any split | Sorting by time; defining the account key; converting currencies with the fixed exchange rates; a log of an amount | Before the split |
| Learns from data | Works out numbers (a mean, a spread, a list of categories, a percentile, a class balance) from the rows it sees | Scaling; resampling; per-currency percentiles; one-hot encoders | After the split, fitted on TRAIN only; validation and test are only transformed |
| Tuned, not fitted | Picks a setting by comparing scores | Model settings; the alert threshold for F1 | On VALIDATION only, then frozen for the test |

## The plan

| Finding | Fix | When | Day | Why (plain words) |
|---|---|---|---|---|
| Laundering is rare (about 1 in 981) | Class weights in the model (e.g. XGBoost scale_pos_weight), or fewer normal rows in TRAIN only. Never rebalance validation or test | after split | 9 | Without help a model can score well by always saying "normal"; weighting makes a missed laundering row cost more, and validation and test must keep the real mix so alert counts stay honest. |
| ACH holds 86.6% of laundering | Not a cleaning step. Report results inside ACH only, and train once with payment format hidden | after split | 10 | This is a property of the data, not an error, so we measure how much the model leans on it instead of removing it. |
| Lopsided time, last 8 days sparse | DONE on Day 4: train Sep 1-6, validation Sep 7-8, test Sep 9-10; Sep 11-18 is a separate stress part (docs/split_definition.md) | the split itself | 4 (done) | The last 8 days hold only 1,108 rows, so equal calendar days would give an odd test set; the split has to fit the shape of the data. |
| 15 hub accounts at bank 070 | Keep them (they are part of the network). Use log counts; compare scores with and without them | features, evaluation | 6, 10 | They are real parts of the money network, so deleting them would break flows; log counts stop them drowning small accounts, and the comparison shows whether they drive the results. |
| 38% of laundering rows in no listed pattern | Still labelled laundering; report as a separate "unlisted" group | labelling | 3 | Dropping them would silently remove 1,968 positives, so we keep them and report them as their own group. |
| 15 currencies | Convert to one currency using the fixed rates (no learning, safe before split), or per-currency ranks (TRAIN only). Compare and ask me | before split / after split | 6 | The fixed rates are a formula (measured as near-constant per currency pair), so they leak nothing; ranks are worked out from the data, so they must come from TRAIN only. |
| 9 duplicates, unsorted file, 8 ids under two banks | Decide drop-or-keep for duplicates; always sort by ts then row_id; account key = (bank, account id) and duplicates kept (decided 2026-12-16) | before split | 3 | These are definitions and fixed rules, not things learned; the 9 surplus duplicate rows are all label 0, so keeping or dropping them is unlikely to matter much (GUESS until tested). |
| Missing values | None found, nothing to do | n/a | done | The notebook counts 0 empty cells in the 11 raw columns. |
| Categorical columns (payment format, currency) | Trees take them directly; the GNN needs one-hot or embeddings | after split | 9, 12 | An encoder learns its list of categories from data, so it is fitted on TRAIN (here there are only 7 formats and 15 currencies, so the risk is small, but we follow the rule). |
| Huge amounts, heavy tail | Log transform; scaling only for the GNN, fitted on TRAIN | after split | 6, 12 | A log is a fixed formula and would be safe even before the split; a scaler learns a mean and a spread, so it is TRAIN only. We apply both in the feature step, after the split. |

## Preprocessing schedule, Days 5 to 12 (one page)

"Learns" means the step works out numbers from data. Every learning step uses the **TRAIN rows only** (Sep 1-6); validation and test are only transformed. A warning mark means a leak risk or a decision for Zayyan. Numbers are counts measured on Day 4 (train rows only unless said otherwise).

| Day | Step | What it learns | Notes |
|---|---|---|---|
| 5 (done) | Metrics (PR-AUC, F1, precision/recall at 100 alerts a day) and simple rule scores | Which payment format is riskiest: ACH (from TRAIN) | Scored on validation only. Each rule's F1 cut-off is chosen on validation. See docs/metrics_definition.md. |
| 6 | Sort by time, then row_id | Nothing | Fixed rule. |
| 6 | Currency: convert with fixed rates, or per-currency ranks | Rates or ranks (from TRAIN) | **Zayyan decides on Day 6.** 9 of 172 currency pairs never occur in train, so conversion would go through US dollars. Rates were near-constant per pair across train and later days (largest gap 0.003%, measured on the pairs seen in both; amounts above 100 only). |
| 6 | Log of amounts and counts | Nothing | No zero or negative amounts exist (0 of 5,078,345). |
| 6 | **Missing step:** history on an equal footing | Nothing | **Zayyan decides on Day 6.** "Transfers so far" covers 1 day on Sep 1 and 9 days by Sep 9, so it grows with the date and would act like a clock. Proposal: a trailing window (for example the last 3 days) so every account-day sees the same length of history. |
| 6-8 | Features at day D use only transfers up to the end of day D | Nothing | **Leak risk**: tested by deleting later rows and checking the feature does not change. |
| 6-8 | **Missing step:** never use date, day number, account id or bank id as inputs | Nothing | **Leak risk.** Date would be a clock. 24,938 of the 30,528 banks appear with fewer than 10 sent transfers in train, so a bank id would be memorised. Use bank size (a count) instead. |
| 7 | **Missing step:** "time until the money moved on" when it never moved on | Nothing | Leave empty and add a yes/no flag; do not fill with a made-up number. |
| 9 | Payment format and currency as categories | The list of categories (TRAIN) | Unseen values go to "other". Reinvestment and Wire have 0 laundering in train, and Reinvestment appears only on Sep 1: a simulator quirk, so report results with format hidden (Day 10). |
| 9 | Class weights (not resampling, no SMOTE) | The positive-to-normal ratio (TRAIN) | About 382 normal to 1 positive among train account-days (1,530,408 to 4,003); about 1,283 to 1 among train transfers (3,246,391 to 2,530). Use the matching ratio for each model. |
| 9 | Model settings | Best settings | Chosen on VALIDATION. |
| 10 | Alert threshold for minority F1 | One cut-off score | **Changed on Day 4:** chosen on VALIDATION, because scores on rows the model learned from are too confident. The top-100-a-day alert budget needs no threshold. |
| 10 | Results by format, hub, pattern, test-day and continuing vs other | Nothing | Validation only until Day 18. |
| 12 | GNN scaling and one-hot columns | Mean, spread, categories (TRAIN) | Fitted once on train rows; the daily growing graph only reads edges up to the scored day. |

Missing values: none (0 empty cells). Rare categories: only 7 formats and 15 currencies, so the "other" bucket is a safety net, not a real issue. High-cardinality ids (bank 30,528 values, account 515,088): never inputs; use counts.

## SMOTE (synthetic oversampling): not used by default

SMOTE invents extra rare-class rows by blending existing ones. We do not plan to use it, for three reasons:

1. **Invented rows have no neighbours.** Our signal is who pays whom. A blended row is not connected to anyone, so it carries no network shape, and the model cannot learn a shape from it.
2. **Class weights are simpler.** For tree models, giving the rare class more weight is the usual alternative and often works about as well. That is a common experience, not something measured on this data (GUESS until we test it).
3. **It distorts scores.** We rank accounts by risk score. Adding invented positives shifts the scores, so they stop reflecting how often laundering really happens.

If SMOTE is ever tried, it is a single comparison run on TRAIN only, and only if Zayyan asks. Validation and test are never resampled.

## Open questions (Zayyan decides; nothing is assumed)

- Decided 2026-12-16 (Day 3): account key = (bank, account id); the 9 duplicates are kept. See docs/label_definition.md.
- Currencies: fixed-rate conversion or per-currency ranks. We compare both and ask (Day 6).
- Decided 2026-12-16 (Day 4): the split and the sparse days (docs/split_definition.md).
- Day 6 (Zayyan decides): how to put history on an equal footing (trailing window, below).
- Whether any SMOTE comparison is wanted (not planned).
