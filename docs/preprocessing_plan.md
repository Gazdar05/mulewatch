# Preprocessing plan

Status: PLAN written 2026-12-16 (decided by Zayyan). Nothing here is implemented yet. Numbers are measured in notebooks/02_eda_hi_small.ipynb; anything not measured is marked GUESS.

## The rule

**Steps that learn nothing from the data may happen before the split. Steps that learn from data (scaling, resampling, per-currency percentiles, thresholds, encoders) are fitted on the TRAIN split only, after Day 4.** Validation and test are only transformed with what TRAIN taught.

## Why there is a rule

The test period stands in for "the future". If a step looks at the test rows to decide how to treat them (for example, computing an average over all rows to centre the data), the model gets a peek at the future and its test score becomes too good to trust. This is called leakage. A step that applies a fixed formula, or only sorts and defines things, learns nothing, so it cannot leak.

## Two kinds of steps

| Kind | What it does | Examples here | Allowed |
|---|---|---|---|
| Learns nothing | Applies a fixed rule that does not depend on the values in any split | Sorting by time; defining the account key; converting currencies with the fixed exchange rates; a log of an amount | Before the split |
| Learns from data | Works out numbers (a mean, a spread, a list of categories, a percentile, a threshold, a class balance) from the rows it sees | Scaling; resampling; per-currency percentiles; one-hot encoders; the alert threshold | After the split, fitted on TRAIN only; validation and test are only transformed |

## The plan

| Finding | Fix | When | Day | Why (plain words) |
|---|---|---|---|---|
| Laundering is rare (about 1 in 981) | Class weights in the model (e.g. XGBoost scale_pos_weight), or fewer normal rows in TRAIN only. Never rebalance validation or test | after split | 9 | Without help a model can score well by always saying "normal"; weighting makes a missed laundering row cost more, and validation and test must keep the real mix so alert counts stay honest. |
| ACH holds 86.6% of laundering | Not a cleaning step. Report results inside ACH only, and train once with payment format hidden | after split | 10 | This is a property of the data, not an error, so we measure how much the model leans on it instead of removing it. |
| Lopsided time, last 8 days sparse | Cut points by row and laundering counts; written rule for the sparse days | the split itself | 4 | The last 8 days hold only 1,108 rows, so equal calendar days would give an odd test set; the split has to fit the shape of the data. |
| 15 hub accounts at bank 070 | Keep them (they are part of the network). Use log counts; compare scores with and without them | features, evaluation | 6, 10 | They are real parts of the money network, so deleting them would break flows; log counts stop them drowning small accounts, and the comparison shows whether they drive the results. |
| 38% of laundering rows in no listed pattern | Still labelled laundering; report as a separate "unlisted" group | labelling | 3 | Dropping them would silently remove 1,968 positives, so we keep them and report them as their own group. |
| 15 currencies | Convert to one currency using the fixed rates (no learning, safe before split), or per-currency ranks (TRAIN only). Compare and ask me | before split / after split | 6 | The fixed rates are a formula (measured as near-constant per currency pair), so they leak nothing; ranks are worked out from the data, so they must come from TRAIN only. |
| 9 duplicates, unsorted file, 8 ids under two banks | Decide drop-or-keep for duplicates; always sort by ts then row_id; account key = (bank, account id) and duplicates kept (decided 2026-12-16) | before split | 3 | These are definitions and fixed rules, not things learned; the 9 surplus duplicate rows are all label 0, so keeping or dropping them is unlikely to matter much (GUESS until tested). |
| Missing values | None found, nothing to do | n/a | done | The notebook counts 0 empty cells in the 11 raw columns. |
| Categorical columns (payment format, currency) | Trees take them directly; the GNN needs one-hot or embeddings | after split | 9, 12 | An encoder learns its list of categories from data, so it is fitted on TRAIN (here there are only 7 formats and 15 currencies, so the risk is small, but we follow the rule). |
| Huge amounts, heavy tail | Log transform; scaling only for the GNN, fitted on TRAIN | after split | 6, 12 | A log is a fixed formula and would be safe even before the split; a scaler learns a mean and a spread, so it is TRAIN only. We apply both in the feature step, after the split. |

## SMOTE (synthetic oversampling): not used by default

SMOTE invents extra rare-class rows by blending existing ones. We do not plan to use it, for three reasons:

1. **Invented rows have no neighbours.** Our signal is who pays whom. A blended row is not connected to anyone, so it carries no network shape, and the model cannot learn a shape from it.
2. **Class weights are simpler.** For tree models, giving the rare class more weight is the usual alternative and often works about as well. That is a common experience, not something measured on this data (GUESS until we test it).
3. **It distorts scores.** We rank accounts by risk score. Adding invented positives shifts the scores, so they stop reflecting how often laundering really happens.

If SMOTE is ever tried, it is a single comparison run on TRAIN only, and only if Zayyan asks. Validation and test are never resampled.

## Open questions (Zayyan decides; nothing is assumed)

- Decided 2026-12-16 (Day 3): account key = (bank, account id); the 9 duplicates are kept. See docs/label_definition.md.
- Currencies: fixed-rate conversion or per-currency ranks. We compare both and ask (Day 6).
- The rule for the sparse last 8 days (Day 4).
- Whether any SMOTE comparison is wanted (not planned).
