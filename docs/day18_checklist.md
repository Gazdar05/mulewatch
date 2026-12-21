# Day 18: before the test days are opened

**Status: prepared; opening approved by Zayyan on 2026-12-21.** Only Zayyan approves the opening. `docs/test_unlock_log.md` has 0 entries.

The test days (Sep 9-10) and the stress days (Sep 11-18) are opened **once**, for the GNN, tree v1 and tree v2 together. After that nothing may change in answer to what they show.

## What is frozen

| Thing | Where | Checked by |
|---|---|---|
| Split, labels, 40 columns, learning rows | `docs/split_manifest.json`, `docs/feature_manifest.json`, `docs/graph_manifest.json` | `scripts/check_protected.py` |
| Tree v1 and its cut-off | `docs/model_manifest.json` | sha256 |
| GNN and its cut-off | `docs/gnn_manifest.json` | sha256 |
| Tree v2 and its cut-off | `docs/tree_v2_manifest.json` | sha256 |
| Which tree is the headline tree (D17) | `docs/tree_v2_manifest.json`, `headline_rule` | `model.headline_tree` |
| How everything is scored | `docs/metrics_definition.md` | `metrics.evaluate`, the same code for all models |

## What will be reported, decided now

1. **PR-AUC on both test days together, with its 95% range, for all three models**, each day on its own, with and without the 15 hubs, and for accounts never positive on Sep 3-6.
2. **F1 at the cut-off frozen on validation.** No cut-off is chosen on the test days.
3. **Precision and recall at 100 alerts a day** (also 50 and 200), always next to the best possible recall.
4. **Breakdowns** by pattern type and payment format, listed and unlisted, continuing and other, and the longer alert lists.
5. **The difference between two models**, measured on the same 200 random re-draws of the accounts (a paired comparison).
6. **The simple rules of Day 5**, scored the same way, as the floor.
7. **Stress days:** only the share of positives flagged at the frozen cut-off. Never precision or PR-AUC.

All models are reported whatever the result, also if the GNN loses.

### The wording rule (needs Zayyan's yes before the opening)

"A is clearly higher than B" may be written only if the 95% range of the paired difference in PR-AUC leaves out 0. Otherwise the words are "no clear difference". The main comparison is the GNN against the headline tree, all accounts. The same comparison without hubs is shown next to it.

Status on 2026-12-21: Zayyan's overnight instructions delegated the opening but did not answer this rule. Until Zayyan says yes, the written reports give the numbers and the 95% ranges only, without the words "clearly higher". The `verdict` column that the script writes applies this rule mechanically; it is a computed column, not a claim.

**Approved by Zayyan on 2026-12-21** (in writing, in the session, before the opening): the wording rule as written above, and the stop lines below as written. Zayyan also approved the one opening with the reason "Day 18: one opening for GNN, tree v1 and tree v2, approved by Zayyan on 2026-12-21".

### When a test number is a finding, not a result (written 2026-12-21, before the opening)

The opening stops being a result, and is written up only as an unexplained finding, if for any of the three models:

- its test PR-AUC (both days together, all accounts) is above **0.70** (the block's stop line), or
- its test PR-AUC is **far above** its validation PR-AUC, which means **more than 0.15 above it**.

Why 0.15: on validation the two days of one model differ by at most 0.051 (tree v1: 0.420 on Sep 7, 0.369 on Sep 8; `compare_validation.csv`). 0.15 is about three times that gap. A smaller jump is within what a change of days can do. A larger one would need an explanation (for example leaked labels) before it could be called a result. The lines, per model: GNN 0.5358 + 0.15 = 0.6858, tree v2 0.4543 + 0.15 = 0.6043, tree v1 0.3929 + 0.15 = 0.5429. A test number far *below* validation is not a stop: it is reported as it is.

Nothing is re-run because of this line: it decides only how the numbers are written up, and whether the work stops for Zayyan.

### Dry run of the test-day code (2026-12-21, validation only)

The rehearsal reads validation from saved files. On the test days three things run that the rehearsal never ran: the edges are built from the split (`graph.part_edges`), every reader carries the unlock reason and log path, and `compare.opened_once` must leave one log line per part. A dry run treated validation as a locked part, with the log sent to a scratch file (`scripts/day18_dryrun.py`, validation-use row 30). Result: validation refused without a reason; one log line for many reads; the built edges equal the saved ones (965,524 transfers, same order and checksum); the scores of all three models were identical; `docs/test_unlock_log.md` was unchanged.

### Three things said in advance

- The 95% range covers luck in which accounts we saw. It does not cover a change of days, and the test has only two.
- A value that was never empty on TRAIN could be empty on a later day. The GNN has no input for that, so it gets the TRAIN average. The trees can read an empty value as it is. The number of such values is printed.
- Scores are per account per day, so they are not comparable with published results on this data, which score transactions.

## The command that opens the test days

Only after Zayyan's written approval, with the date filled in:

```
.venv/Scripts/python scripts/compare_models.py final --reason "Day 18: one opening for GNN, tree v1 and tree v2, approved by Zayyan on <date>"
```

It refuses and opens nothing if: no reason is given, the unlock log already has an entry, a file in `src`, `scripts`, `configs`, `docs` or `tests` is not committed, a protected file changed, a model file has another sha256, or the rehearsal did not pass with these same model files.

It writes two lines into `docs/test_unlock_log.md`: one for the test part, one for the stress part.

### If it stops half-way

The saved split files are opened first, so the log line can exist before a result does. In that case: **don't run it again.** Keep the log and the error, and ask Zayyan. A repeat after a crash needs a new approval, and it is written down as a second opening.
