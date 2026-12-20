# Day 18: before the test days are opened

**Status: prepared, not opened.** Only Zayyan approves the opening. `docs/test_unlock_log.md` has 0 entries.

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
