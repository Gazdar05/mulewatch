# Tree v2 (Day 17b): the tree model with the same number of tries as the GNN

Approved by Zayyan on 2026-12-18 (Day 11, option 6b-ii) and in the block plan of 2026-12-19 (D16, D17). Code: `scripts/train_tree_v2.py`, `model.fit(..., extra=...)`. Settings: `configs/tree_v2.toml`. Tests: `tests/test_train_tree_v2.py`.

## Why a second tree

The GNN got 8 validation tries; tree v1 got 4. More tries means more chances to look good, so a fair comparison needs equal budgets. Day 10 also found that some tree v1 fits were fragile: a few leaves gave exploding scores. Tree v2 adds settings that keep single leaves calm (**regularisation**). **Tree v1 stays frozen and is still reported.**

## What stays the same as tree v1

The 40 columns, the learning rows (Sep 3-6 without the 15 hubs), the class weight rule, 15 leaves, at least 200 rows per leaf, the seed, and one fixed recipe that gives identical results every time.

## What may change (`docs/model_plan_v2.json`, fixed on Day 11)

| Setting | In plain words | Values tried |
|---|---|---|
| `lambda_l2` | a penalty on large leaf values | 0, 1, 10 |
| `min_sum_hessian_in_leaf` | how much evidence a leaf needs before it may exist | 0.001, 1, 10 |
| `max_delta_step` | a cap on how far one leaf can move a score (0 = no cap) | 0, 1 |
| `learning_rate` | how big each tree's step is | 0.05, 0.1 |

That is 36 combinations. The code refuses any other setting.

## The order, with every rule written before the step it guards

1. **TRAIN holdout:** all 36 settings, fitted on Sep 3-5 and checked on Sep 6. Early stopping picks the number of rounds.
2. **Stability filter:** a setting that gives any Sep 6 row a raw score above 30 can't become a try (the same limit as the GNN's).
3. **Freeze:** the 8 stable settings with the highest Sep 6 PR-AUC go into `docs/model_plan_v2_tries.json`, which is committed before any validation read.
4. **8 validation tries**, one row each in the tuning log and in `docs/validation_use_log.md`.
5. **Rule P:** go from the fewest settings changed against tree v1 to the most, then from smaller to larger values. Take the first try at or above the lower 95% end of the best try.
6. **Final fit, twice.** Both must give identical scores. The F1 cut-off is chosen on validation and frozen.
7. **Headline rule (D17, commit 3e16245, before any tree v2 validation read):** tree v2 is the headline tree only if the lower 95% end of its validation PR-AUC is **above 0.3929**, tree v1's PR-AUC. Otherwise tree v1 is. Both are always reported.
8. **Shuffled labels**, TRAIN only: the frozen setting with scrambled answers must stay below twice the base rate.

The leak stops of the block stay on in every run: no score above 0.70, and new accounts never above all accounts.
