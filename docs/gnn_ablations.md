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
