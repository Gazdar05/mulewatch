# GNN ablations (Day 16): which part of the model does the work

Approved by Zayyan in the block plan of 2026-12-19 (D9, D10). Code: `src/mulewatch/ablations.py`, `scripts/gnn_ablations.py`. Tests: `tests/test_ablations.py`. Log: `docs/results/gnn_ablations.csv` (one row per run, never replaced).

## In plain words

An **ablation** removes or changes one part of a model, trains it again, and looks at how far the score moves. If the score hardly moves, that part was not doing much.

## Rules, written before the first run

1. **TRAIN only.** Every run fits on Sep 3-5 and is checked on Sep 6. No validation, test or stress row is read.
2. **Reported only.** Nothing changes because of a number here: not the frozen GNN, not its settings, not the neighbour budget of 25.
3. **The base** is the setting that rule P picked on Day 15 (`docs/gnn_manifest.json`). Each ablation changes one thing against it.
4. **Luck first.** The base is also run with two more seeds. A change smaller than the distance between those three runs is not called a difference. With one run per ablation, only clear changes may be described in words.
5. **The stops stay on**: a score above 0.70, or new accounts above all accounts, stops the work. A run that does not fit below 6,500 MiB stops too.
6. **These scores are not results.** The training round is picked on Sep 6, so every number here is slightly too good. They are only compared with each other.

## The list

| Name | What changes | The question it answers |
|---|---|---|
| base (3 seeds) | nothing | how much does luck move the score? |
| no graph | no account hears from anyone; the same 51 inputs | does the network of transfers help at all? |
| 1, 2 or 3 layers | how many steps away an account can hear | do partners of partners matter? |
| budget 10 / budget all | at most 10 transfers per direction per step, or all of them | is the cap of 25 a loss or a help? |
| no edge inputs | amount, payment format, self-transfer and age are set to 0 | does the model need the details of a transfer, or only who traded with whom? |
| no tree columns | only "active today" is left of the 51 account inputs | can the graph do the job without the 40 hand-made columns? |
| hears from payers only / payees only | one direction of messages is removed | which direction carries the signal? |
| growing graph | every transfer since Sep 1, not the last 3 days | does a longer memory help? |
| ego ids | one extra input marks the accounts being scored | does it help to know which account is being asked about? |
| transfers rolled up | the model learns which **transfers** are laundering; an account gets its highest transfer score | is it better to learn on transfers than on accounts? |

**One leak check is run next to the list (D11):** the frozen setting is trained on scrambled answers for its fixed 13 epochs and scored once, with 3 seeds. Each must stay below twice the base rate. The Day 14 check used the default setting; this one uses the setting that was frozen.

The transfer version reads the labels of TRAIN transfers as targets. They are never an input and never sit inside the graph. Its scores are still account-day scores, so they are comparable here, and not comparable with published transaction results.

## Hard stop of 2026-12-21: the shuffled check of the frozen setting

The first run with scrambled answers (seed 0) scored **0.0077** on Sep 6. The stop line is 0.0073 (twice the base rate of 0.0037). Work stopped. The failed run stays in `docs/results/gnn_ablations.csv`.

### Diagnosis (looked for after the failure, so weaker than a test set in advance)

`scripts/diagnose_shuffle.py`, TRAIN Sep 3-6 only, numbers in `docs/results/gnn_shuffle_diagnosis.csv`. The frozen setting and its 13 epochs.

| Trained on | Runs | Average Sep 6 PR-AUC | Lowest - highest | Runs above 0.0073 |
|---|---|---|---|---|
| Scrambled answers | 10 | 0.0052 | 0.0029 - 0.0099 | 2 |
| Nothing (random weights, no label used) | 10 | 0.0042 | 0.0027 - 0.0084 | 1 |

- A network that never saw a label also crosses the line, so crossing it is not by itself evidence of a leak.
- One input alone, the ACH share of an account's transfers, scores 0.0283 on Sep 6. A random network that happens to rank by it beats guessing by luck. The score of seed 0 has a rank correlation of 0.58 with it.
- The shuffle works: each run kept the 1,979 positives, about as many stayed positive as chance predicts, and the real labels were not changed.

**What this does not settle.** The scrambled runs averaged a little higher than the untrained ones, and 10 runs each cannot tell that apart. A shuffled-label check cannot find features that look into the future; other tests cover that.

**Decision (Zayyan, 2026-12-21, option 1 of 3):** accept the finding and continue. The 0.0073 line is unchanged and no rule, setting or model changes. A stop in any later run still stops the work.

## Results (TRAIN holdout; for comparing with each other only)

Every number is a row of `docs/results/gnn_ablations.csv`. The base ran with 3 seeds: 0.5118, 0.4941, 0.4903, a distance of 0.0215. A change against the base (seed 0, 0.5118) smaller than that is not called a difference.

| Name | Sep 6 PR-AUC | Change | Called a difference? |
|---|---|---|---|
| base | 0.5118 | | |
| no graph | 0.3964 | -0.1154 | **yes, worse** |
| hears from payees only | 0.4128 | -0.0990 | **yes, worse** |
| no tree columns | 0.4496 | -0.0621 | **yes, worse** |
| growing graph | 0.4637 | -0.0481 | **yes, worse** |
| 1 layer | 0.4941 | -0.0177 | no |
| budget all | 0.4973 | -0.0145 | no |
| ego ids | 0.4977 | -0.0140 | no |
| hears from payers only | 0.4982 | -0.0136 | no |
| no edge inputs | 0.4998 | -0.0120 | no |
| budget 10 | 0.5049 | -0.0069 | no |
| 3 layers | 0.5076 | -0.0042 | no |
| transfers rolled up | 0.5169 | +0.0051 | no |

- **The network of transfers matters**, and so does the direction: hearing from the accounts that paid an account is enough, hearing only from the accounts it paid is not.
- **The 40 hand-made columns still help.** The graph does not replace them.
- **A longer memory did not help:** the growing graph scored lower than the 3-day window.
- **No clear effect** from a second layer, the neighbour cap, the transfer details, the account marker or learning on transfers. One run each cannot show small effects.
- All runs passed the leak stops and the stability filter. Peak GPU memory stayed at or below 1,030 MiB. The 3-layer run took 14,207 s, against 195-850 s for the others; the cause was not investigated.
- The shuffled checks: seed 0 0.0077 (hard stop, above), seeds 1 and 2 0.0029 and 0.0035.

Nothing changes because of these numbers: the frozen GNN, its settings and the budget of 25 stay.
