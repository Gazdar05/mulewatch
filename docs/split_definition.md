# Split definition (Day 4)

Decided by Zayyan on 2026-12-16, from counts only (no model exists yet, so no model result influenced any choice). Code: `src/mulewatch/splits.py` and `src/mulewatch/sql/splits_*.sql`. Build it with `scripts/build_splits.py`. Counts use the labels from Day 3 (`docs/label_definition.md`).

## What it decides

Which rows the model **learns from** (train), which rows we **tune settings on** (validation), and which rows are the **final exam** (test). Everything is cut by calendar day, at midnight, in time order. Nothing is shuffled. The tree model and the GNN load the same saved files (CLAUDE.md rule 13).

## The four parts

```
Sep:   1    2    3    4    5    6  |  7    8  |  9   10  | 11 ... 18
       [========= train =========]  [validation] [  test  ]  [ stress ]
       learn here                   tune here     exam       reported on its own
```

| Part | Days | Transfers | Active account-days | Positive account-days | Positive accounts | Laundering transfers | Hub account-days (positive) |
|---|---|---|---|---|---|---|---|
| train | Sep 1-6 | 3,248,921 | 1,534,411 | 4,003 | 3,471 | 2,530 | 90 (69) |
| validation | Sep 7-8 | 965,524 | 450,244 | 1,629 | 1,497 | 1,036 | 30 (27) |
| test | Sep 9-10 | 862,792 | 494,707 | 1,499 | 1,397 | 956 | 30 (21) |
| stress | Sep 11-18 | 1,108 | 923 | 922 | 715 | 655 | 0 |

All 15 hubs appear in train, validation and test; none is active in the stress days. The same account can appear in several parts, so accounts are not split; transfers and account-days are.

## The rules

1. **Whole days, in order.** Train comes before validation, which comes before test. A later part never contains rows from an earlier day (`tests/test_splits.py` checks this and the midnight boundary).
2. **Train** is the only data models and preprocessing steps may learn from (CLAUDE.md rule 14). **Validation** is for choosing settings and, later, the alert threshold. The final model stays trained on train only.
3. **Test is opened once**, at the end (Day 18), for both models together. The Day 10 results table shows **validation only**. Loading `test` or `stress` through `splits.load_split` raises an error unless a reason is passed, and every unlock adds a line to `docs/test_unlock_log.md`, which is committed. This stops accidents; it cannot stop someone determined to cheat.
4. **The stress days (Sep 11-18) are never in the main score.** 922 of the 923 active account-days there are positive, so any ranking looks perfect. They are reported on their own, and only as "how many of the 922 positives did the model flag", never as precision or PR-AUC.
5. **Attempts that cross a cut are accepted and reported.** Of 1,499 positive test account-days, 573 touch a laundering attempt that began before Sep 9 ("continuing"); in validation it is 603 of 1,629 (began before Sep 7). Results are shown for "continuing" and "other" separately. Unlisted laundering rows belong to no attempt, so they are counted as "other". Date, account id and bank id are never model inputs.
6. **A checksum guards the split.** `docs/split_manifest.json` (committed) holds the cut days, the counts above and a SHA-256 of the sorted (row id, part) and (account, day, part) lists. `splits.verify` and every `load_split` recompute it from the Parquet files, so a silent change stops the run.

## What the GNN may see (daily growing graph)

To score day D, the graph holds edges up to the end of day D, never later. The training graph is Sep 1-6 only.

```
score train day Sep 3     edges: Sep 1 .. Sep 3
score train day Sep 6     edges: Sep 1 .. Sep 6          (training graph ends here)
tune on Sep 7             edges: Sep 1 .. Sep 7
tune on Sep 8             edges: Sep 1 .. Sep 8
test on Sep 9             edges: Sep 1 .. Sep 9
test on Sep 10            edges: Sep 1 .. Sep 10
```

Edges up to the end of Sep 6 number 3,248,921; up to Sep 8, 4,214,445; up to Sep 10, 5,077,237 (all counts). Labels of validation, test and stress rows are never used as inputs. This is the same rule as the tree model's features.

## Files (written to `data/splits/`, not committed)

| File | One row per | Columns |
|---|---|---|
| `split_days.parquet` | calendar day | `day`, `part` |
| `split_transactions.parquet` | transaction | `row_id`, `part` |
| `split_account_days.parquet` | active account-day | `node_id`, `day`, `part` |
| `split_positive_overlap.parquet` | positive account-day | `node_id`, `day`, `part`, `continuing` (reporting only, never a feature) |

## What this split does NOT fix

- Attempts that cross a cut still give the model a head start on "continuing" positives (573 of 1,499 in test). We report them separately instead of hiding them.
- The test days are Friday and Saturday and look different: Sep 9 has 346,684 active accounts, Sep 10 has 148,023. Train contains one Saturday and one Sunday (Sep 3 and 4, about 147,000 active accounts each). Results are reported per test day as well.
- Validation (Wednesday and Thursday) has no weekend day. Whether that matters for tuning is not measured.
- Every simulator quirk remains. Results are "evaluated on a public synthetic benchmark".
- Counts here use all labels, which is fine for choosing a split and not a model result.
