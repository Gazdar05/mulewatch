# GNN definition (Day 14: the model, training and the TRAIN holdout; Day 15: validation and the final model)

Approved by Zayyan in the block plan of 2026-12-19 (D2 model, D3 path rule, D4 recipe, D5 grid and stability filter, D6, D8 seeds, D11 shuffled labels, D13 settings file, D14 run log). Code: `src/mulewatch/gnn.py`, `scripts/train_gnn.py`. Settings: `configs/gnn.toml`. Tests: `tests/test_gnn.py` (no torch, also on CI), `tests/test_gnn_torch.py` (torch), `tests/test_train_gnn.py`. Run log: `docs/results/gnn_runs.csv` (one row per run, never replaced); per-epoch histories in `runs/*.json` (gitignored). The graph is defined in `docs/graph_definition.md` (Day 12) and the sampling in `docs/sampling_definition.md` (Day 13).

**Day 14 reads TRAIN only.** Every run fits on Sep 3-5 and is checked on Sep 6, which is also a TRAIN day. Validation (Sep 7-8) was read 0 times. Test and stress stay locked; the unlock log has 0 entries.

## In plain words

A graph neural network (GNN) gives every account a short list of numbers, its "description". In each step (a **layer**) every account collects messages from the transfers it took part in and updates its description. A message carries the partner's description plus the transfer's own details: amount, payment format, self-transfer or not, and age in days. After 2 or 3 steps, an account's description holds information from its partners and from its partners' partners. A small final network (the **head**) turns the description into one number, the raw score: higher means more suspicious.

Training shows the model the learning rows of Sep 3-5 with their labels, many times over (each round is an **epoch**). After every epoch the model scores Sep 6, and the epoch with the best Sep 6 score is kept (**early stopping**). Sep 6 is a TRAIN day, so this check never touches validation.

## The model (D2)

- **Input layer:** the 51 node inputs of Day 12 (the 40 tree columns, scaled on TRAIN, the empty flags and "active today") become `hidden` numbers.
- **Message steps:** `layers` steps. Each step has one GINE convolution per direction:
  - `sends`: an account hears from the accounts that paid it;
  - `rev_sends`: an account hears from the accounts it paid.

  GINE (Graph Isomorphism Network with Edge inputs) adds the transfer's 10 edge inputs to every message. The two directions are added together. `aggr` says how one step combines the messages an account hears: `sum` adds them up, `mean` averages them.
- **Head:** two small layers that give one raw score per seed. Only seeds (the tree's learning rows; hubs never) are scored or learned from.

### Day 14 finding: adding up a hub's messages overflowed

On the real Sep 3 graph a hub hears from up to 56,606 transfers in one direction. Measured with random weights, before any training:

| Aggregation | Precision | Layer 1, largest value | Layer 2 |
|---|---|---|---|
| sum | mixed (16-bit) | 3,418.75 | **not a number (NaN)** |
| sum | 32-bit | 28,720.6 (a hub) | 209,800 at a hub; ordinary accounts up to 23,556 (99.9th percentile) |
| mean | mixed | 16.39 | 5.25 |
| mean | 32-bit | 16.40 | 5.25 |

16-bit numbers stop at 65,504, so adding tens of thousands of messages breaks them. The fix (in `gnn.build_model`):
1. every message and every sum is made in 32-bit numbers;
2. with `norm = "layer"`, the sum is rescaled (LayerNorm: each account's numbers are brought back to an average size) before the step's small network reads it.

This keeps `sum` available as a grid choice instead of silently dropping it. The cost is memory: the full-batch path peaked at 5,015 MiB on the real holdout, against 3,991 MiB for the Day 13 probe network (which made its sums in 16-bit numbers). A GPU test (`test_a_huge_hub_stays_finite_in_mixed_precision`, 60,000 payers into one hub) fails when the sums are put back into 16-bit numbers.

## Training (D4)

- **Loss:** binary cross-entropy on the seeds only. A positive counts negatives ÷ positives times as much as a negative, counted on the **fitting** seeds (Sep 3-5: 519,229 rows, 1,979 positive, weight 261.369, the same as the tree's Day 9 holdout). `model.class_weight` refuses any day outside Sep 3-6.
- **Optimiser:** AdamW, learning rate from the settings, weight decay 0.01.
- **Mixed precision** on the GPU (most arithmetic in 16-bit numbers, sums in 32-bit), with gradient scaling.
- **Gradient clipping** at 1.0: no single step can move the weights too far.
- **Order:** the order of the fitting days is shuffled every epoch, with a seed (`gnn.day_order`).
- **Early stopping** on Sep 6 PR-AUC: the best epoch's weights are kept. For a final fit there is no check day, and the number of epochs is frozen (given, never rescaled).
- **Day rule:** fitting days must be TRAIN learning days (Sep 3-6), and the check day must come after every fitted day (`gnn.check_fit_days`).
- **Determinism:** seeds fixed; `torch.use_deterministic_algorithms(True, warn_only=True)`. Some GPU operations have no deterministic version, so two runs with the same seed can differ slightly. This is measured, not assumed (see seed noise).
- **Memory line:** the script caps PyTorch at 6,500 MiB, so a run that does not fit stops with an error instead of spilling into slow system memory.

Epochs differ by path. Full batch: one epoch is one update per fitting day (3 updates); limits 400 epochs, patience 40. Sampled: one epoch covers every seed once in batches of 2,048 (254 updates over Sep 3-5); limits 60 epochs, patience 8. Sampled scoring uses a fixed seed, so the same model always gives the same scores.

## The D3 path rule (applied as written)

Both paths with the default settings (width 64, 2 layers, sum, learning rate 0.001, seed 0):

| Path | Sep 6 PR-AUC (95% range) | New accounts | Best epoch of run | Time | Peak memory | Stability filter |
|---|---|---|---|---|---|---|
| full batch | 0.4106 (0.3804-0.4458) | 0.3245 | 215 of 255 | 329 s | 5,015 MiB | unstable: a raw score of 58.5 (limit 30) |
| sampled, budget 25 | **0.4687 (0.4362-0.5036)** | 0.3956 | 27 of 35 | 2,698 s | 294 MiB | stable |

Rule: the higher Sep 6 PR-AUC wins; if sampled is higher but the full batch is inside sampled's 95% range, the full batch wins. The full batch's 0.4106 is below sampled's lower end of 0.4362. **Main path: sampled** (`configs/gnn.toml`, commit 0d8ac22). The full-batch path stays in the code and in the tests.

A likely reason, stated as a guess and not tested: sampling caps what a hub passes on at 25 transfers per direction per step, while the full batch adds all of them. This fits the full batch's exploding raw score. Day 16 can test it.

The sampled run's 2,698 s was slower than the machine allows: two later epochs with the same setup took 18.1 s and 17.4 s, against about 77 s each in that run. The code was the same; the cause was the state of the machine at the time, and every run's time is in the log.

For scale, not a comparison of models: the tree's Day 9 TRAIN holdout (15 leaves, minimum leaf 200, the frozen v1 setting) reached 0.3484 on Sep 6, and 0.2673 on new accounts (`docs/results/holdout.csv`). Both are TRAIN-only checks with the same fit and check days.

## Shuffled labels (D11), seed noise (D8) and the grid (D5)

All numbers below are rows of docs/results/gnn_runs.csv (TRAIN holdout: fit Sep 3-5, check Sep 6; validation, test and stress untouched). Base rate on Sep 6 is 0.003655; the shuffled-label stop line is twice that, 0.00731.

### Shuffled labels (D11): a failed first run, then the approved fixed-epoch check

| Run | Sep 6 PR-AUC | Verdict |
|---|---|---|
| Shuffled, early stopping on the true Sep 6 labels (seed 0) | 0.0140 | **Failed the line (hard stop).** The model was picked at its best Sep 6 epoch, so the check day itself leaked in through the choice of epoch. Kept in the log as a finding. |
| Untrained networks, 10 seeds, no labels used | 0.0028 to 0.0094 (one of ten, 0.0094, is above the line) | Shows how far pure luck reaches when you pick a best epoch. |
| Shuffled, fixed 27 epochs, scored once, seeds 0, 1, 2 | 0.0039, 0.0039, 0.0042 | **Pass**, all about the base rate and far below 0.0073. |

Why this is fair: the tree's Day 10 check also used a fixed number of rounds and scored once. Zayyan approved this version after the hard stop. The real GNN still uses early stopping on Sep 6, so its holdout score carries a small selection optimism (see "What this does NOT allow").

### Seed noise (D8), same settings, seeds 0, 1, 2

Sep 6 PR-AUC 0.4687, 0.4811, 0.4833: spread 0.0146 (the 95% ranges are each about 0.07 wide). Differences between settings smaller than this are noise.

### The grid (D5): 16 settings, seed 0, sampled path, all stable

Mean aggregation wins at every width and depth when the learning rate is 1e-3. The best Sep 6 PR-AUC values are: h128 l2 mean 0.5148, h128 l3 mean 0.5139, h64 l2 mean 0.5118, h64 l3 mean 0.5076. The sum rows sit at 0.42 to 0.48. A learning rate of 3e-4 was worse in 7 of 8 pairs (the exception is h128 l3 sum, where 3e-4 is better, 0.4681 against 0.4523). Peak GPU memory stayed at or below 1,895 MiB. All 16 pass the stability filter (no non-finite value, no raw score above 30, no diverging loss), although h128 l2 sum at 3e-4 comes close with a largest score of 29.66.

The full table is in docs/results/gnn_runs.csv (rows starting `grid-`). The top 8 and the diversity rule are applied and frozen on Day 15 before any validation read, not here. One slow row (h128 l3 sum lr 1e-3, 5,365 s) was an environment slowdown like the first sampled run; the numbers do not depend on it.

## Tests and planted bugs

`tests/test_gnn.py` (no torch, 18 tests), `tests/test_gnn_torch.py` (13 tests) and `tests/test_train_gnn.py` (7 tests).

The toy world for the torch tests has 300 accounts with random inputs. Accounts 0-29 are "sources". Every other account is paid by 2 random non-sources, and 30 of them are also paid by a source. Those 30 are the positives. An account's own inputs say nothing about its label, so only a model that reads who paid it can find them. Both paths reach a toy PR-AUC above 0.9, where guessing gets about 0.11. With shuffled labels the model stays below 0.35.

Planted bugs, each made the named test fail:

| Planted bug | Caught by |
|---|---|
| a fitted day allowed as the check day | test_fit_days_must_be_train_learning_days_and_the_check_day_later |
| training skips the day rule | test_training_refuses_a_check_day_that_was_fitted |
| the loss weight also counts the check day (first missed: every toy day had the same share of positives; the test now uses a check day with a different share) | test_loss_weight_comes_from_the_fitting_seeds_only |
| early stopping keeps the last epoch, not the best | test_early_stopping_keeps_the_best_epoch |
| the day order is not reshuffled each epoch | test_day_order_is_seeded_and_changes_between_epochs |
| every account is scored, not only the seeds | test_model_gives_one_score_per_seed_without_labels |
| sampled scoring without a fixed seed | test_sampled_scoring_is_repeatable |
| hub sums made in 16-bit numbers (first missed: the toy hub's messages were too small to overflow; the toy payers' inputs were raised from 3 to 30) | test_a_huge_hub_stays_finite_in_mixed_precision |
| edge inputs dropped | test_model_is_the_approved_design |
| a diverging loss not caught | test_stability_refuses |
| the path rule ignores the 95% range | test_path_rule |
| the run log replaces an existing run | test_run_log_appends_and_refuses_bad_rows |
| "new accounts" counted from the check day instead of the fitting days | test_holdout_report_counts_new_accounts_from_the_fitting_seeds_only |
| D6 also sends width 128 with 2 layers to sampling | test_d6_runs_only_width_128_with_3_layers_sampled |
| one learning rate missing from the grid | test_grid_is_the_approved_16_settings |
| the shuffled-label stop line uses "above" instead of "at or above" | test_hard_stops |
| the "new accounts above all accounts" stop switched off | test_hard_stops |
| the check day moved to Sep 7 (validation) | test_the_script_never_names_validation_test_or_stress_data |
| the shuffled check's fixed epochs read from the full-batch run (215) instead of the default sampled run (27) | test_shuffled_check_uses_the_fixed_epochs_of_the_default_sampled_run |
| the shuffled stop line applied only to the old kind name, not to the fixed-epoch runs | test_only_shuffled_runs_meet_the_shuffled_stop_line |
| untrained networks allowed to trigger hard stops (first missed: the test's numbers never reached a later stop rule; strengthened with a case where new accounts score above all accounts) | test_only_shuffled_runs_meet_the_shuffled_stop_line |

21 of 21 caught (three only after the tests were strengthened, as noted).

## What this does NOT allow us to claim

- The Sep 6 numbers of Day 14 are not results. They choose settings on TRAIN only. The validation numbers are in the Day 15 part below, and nothing here is a test result.
- The GNN scores account-days, so these numbers are not comparable with published AMLworld results, which score transactions.
- Nothing is a claim about real banks: evaluated on a public synthetic benchmark.

# Day 15: eight validation tries and the final GNN

Approved by Zayyan in the block plan of 2026-12-19 (D5, D7, D8, D11) and repeated on 2026-12-20 (`docs/block_conditions.md`). Code: `scripts/gnn_validation.py`, the Day 15 rules in `src/mulewatch/gnn.py`, `report.breakdowns`. Numbers: `docs/results/gnn_tuning_log.csv`, `results.csv`, `gnn_pattern_breakdown.csv`, `gnn_format_breakdown.csv`, `gnn_budget_curve.csv`. The notebook is `notebooks/15_gnn_validation.ipynb`.

## The order, and proof that the rules came first

| Step | Commit |
|---|---|
| Rule P (D7), the 8-tries rule (D5), the "two fits agree" line (D8) | c7c22e7 |
| The 8 tries frozen, `docs/model_plan_v2_gnn_tries.json`, sha256 `7552d3d5d73bcecd...` | 14e4dc1 |
| First GNN read of validation (try 1) | after 848e694 |
| All 8 tries logged | e2d6d2a |
| Final fit, manifest | 1c687ab |

The first try row and the first validation log row were written after 848e694; every try row carries the commit and the sha256 of the frozen file. Commit 6f99723 (partial tries log, made while the tries were running) changed no code or settings.

## The 8 tries

The 8 best stable settings of the Day 14 grid. Their Sep 6 scores span 0.0460, wider than the seed noise of 0.0146, so they are not near-copies and the diversity rule was not needed. Each was fitted on Sep 3-6 (743,830 learning rows, no hubs) for the number of epochs its holdout run had chosen. Each then scored all 450,244 account-days of Sep 7-8.

| Try | Epochs | PR-AUC (95% range) | Without hubs | New accounts | Largest raw score | Time | Peak memory |
|---|---|---|---|---|---|---|---|
| h128 l2 mean 1e-3 | 14 | 0.5432 (0.5193-0.5678) | 0.5513 | 0.4777 | 15.1 | 301 s | 497 MiB |
| h128 l3 mean 1e-3 | 14 | 0.5504 (0.5257-0.5732) | 0.5587 | 0.4792 | 10.0 | 634 s | 1,888 MiB |
| **h64 l2 mean 1e-3** | 13 | **0.5358 (0.5133-0.5619)** | 0.5441 | 0.4685 | 13.8 | 286 s | 296 MiB |
| h64 l3 mean 1e-3 | 13 | 0.5346 (0.5115-0.5576) | 0.5424 | 0.4681 | 9.8 | 510 s | 1,027 MiB |
| h128 l3 mean 3e-4 | 13 | 0.5331 (0.5100-0.5546) | 0.5407 | 0.4622 | 10.7 | 575 s | 1,887 MiB |
| h128 l2 sum 1e-3 | 13 | 0.5193 (0.4976-0.5439) | 0.5271 | 0.4508 | 17.0 | 258 s | 499 MiB |
| h128 l2 mean 3e-4 | 13 | 0.5154 (0.4926-0.5393) | 0.5237 | 0.4465 | 16.8 | 267 s | 499 MiB |
| h64 l2 sum 1e-3 | 27 | 0.5135 (0.4904-0.5393) | 0.5218 | 0.4564 | 28.7 | 536 s | 295 MiB |

Leak stops (D11), checked after every try: no score above 0.70, and new accounts always below all accounts. No try came near the memory line of 6,500 MiB.

## Rule P and the final model

Best try: h128 l3 mean, lower end 0.5257. Going from simplest to most complex, the first try at or above that line is **h64 l2 mean, learning rate 0.001**, the simplest one on the list. It scores 0.0147 below the best try, about the size of seed noise.

It was fitted twice. The D8 line allowed a PR-AUC difference of 0.0015 and asked for 95 shared accounts in each day's top 100. The two fits gave **identical scores for every account**, so the sampled path is repeatable on this machine.

Frozen in `docs/gnn_manifest.json`: model file sha256 `eba558e1d5b45089...` (`models/gnn_day15.pt`, not in git), scoring seed 0, F1 cut-off 3.6934 on the raw score.

## Results on validation (Sep 7-8, 1,629 positive)

| View | GNN PR-AUC (95% range) | Tree v1 | GNN at 100 a day: precision, recall / ceiling |
|---|---|---|---|
| All | **0.5358** (0.5133-0.5619) | 0.3929 (0.3685-0.4154) | 1.00, 12.28% / 12.28% |
| Without the 15 hubs | 0.5441 (0.5222-0.5682) | 0.3995 (0.3713-0.4256) | 1.00, 12.48% / 12.48% |
| New accounts | 0.4685 (0.4462-0.4903) | 0.3116 (0.2855-0.3363) | 1.00, 15.05% / 15.05% |
| Sep 7 / Sep 8 | 0.5539 / 0.5203 | 0.4201 / 0.3691 | 1.00 / 1.00 |

F1 at the cut-off chosen on these same days: 0.560 (tree v1: 0.437). Both are slightly flattering.

**What is better.** The 95% ranges of the GNN and of tree v1 don't overlap in any of the three views. At 500 alerts a day the GNN's precision is 0.734 against 0.567. At 1,000 a day it finds more of all 8 named schemes, for example scatter-gather 91.8% against 75.3%.

**What is not better.**
- At 100 a day it finds 0 of 651 unlisted positives, like tree v1. At 1,000 a day it finds 9.7% against 7.8%.
- It finds 0 of 208 positives whose laundering was paid by cheque, credit card, cash or Bitcoin, even at 1,000 a day.
- At 100 a day it finds less than tree v1 for 5 of the 8 named schemes. Bipartite falls from 13.4% to 3.1%.

A perfect list of 100 a day says that part of this simulator's laundering is easy to spot. It is also a reason to look for a leak again: Day 16 repeats the shuffled-label check for this exact setting, on TRAIN only.

## Tests and planted bugs (Day 15)

`tests/test_gnn.py` (rules, no torch), `tests/test_gnn_validation.py` (the script's guards), `tests/test_report.py`.

| Planted bug | Caught in |
|---|---|
| rule P takes the best try; sum before mean; "above" instead of "at or above"; width before layers (4 bugs) | test_gnn.py |
| unstable settings allowed as tries; the diversity rule never used (2) | test_gnn.py |
| the agree line ignores the alert lists; uses the best day instead of the worst (2) | test_gnn.py |
| a changed training setting slips into the settings file | test_gnn.py |
| an uncommitted tries file accepted; a file changed after the commit accepted; freezing twice (3) | test_gnn_validation.py |
| a ninth try; a logged try runs again; the final fit before all 8 tries (3) | test_gnn_validation.py |
| the validation read logged after the scoring instead of before | test_gnn_validation.py |
| validation labels handed to the graph; the Sep 8 graph used for Sep 7 (2) | test_gnn_validation.py |
| the 0.70 and new-accounts stops switched off | test_gnn_validation.py |
| another model file accepted; saved weights not loaded (2) | test_gnn_validation.py |
| the new-accounts view keeps known accounts | test_report.py |

22 of 22 caught.

## What Day 15 does NOT allow us to claim

- Not a final result. The setting and the cut-off were chosen on these two days, so the numbers are somewhat optimistic. The test days stay locked until Day 18.
- Not yet a fair win over "the tree": tree v1 had 4 tries, the GNN 8. Tree v2 gets 8 on Day 17b.
- Not comparable with published AMLworld results, which score transactions. Nothing here says anything about real banks.
