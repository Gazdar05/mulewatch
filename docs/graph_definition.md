# Graph definition (Day 12)

Decided by Zayyan on 2026-12-18 as 1a, 2c, 3a + 3c, 4a + 4b, 5a, 6. Code: `src/mulewatch/graph.py`, `src/mulewatch/sql/graph_edges.sql`, `scripts/build_graph.py`. Checks and sizes: `docs/graph_manifest.json`. Tests: `tests/test_graph.py`, `tests/test_build_graph.py`.

## What the GNN sees for one scored day D

```
Sep:      ...   D-2      D-1       D    | D+1 ...
edges           [====== window ======]  |  never
node inputs                       day-D row only
label                             day-D label, on seed rows only, never an input
```

- **A node is an account** (515,088; `node_id` from Day 3). There is one graph per scored day, as decided on Day 4.
- **Edges: one per transfer, in the 3-day window.** The window runs from 00:00 on D-2 up to, **not including**, 00:00 on D+1. That is the same look-back as the tree's columns.
  - A transfer at exactly 00:00 on D+1 belongs to D+1, because the split cuts at midnight.
  - The growing graph (every transfer since Sep 1) is kept as a Day 16 ablation.
- **Edge inputs (10)**, in `graph.EDGE_FEATURES`:
  - `log_usd`: log of 1 plus the dollars paid, using the TRAIN rates from Day 6;
  - 7 payment-format flags;
  - `self_transfer`;
  - `age_days`: 0, 1 or 2 days before D.
- **Node inputs (51)**, in `graph.NODE_INPUTS`:
  - the 40 tree columns of day D;
  - an "empty" flag for each of the 10 columns that can be empty;
  - `active_today`.

  The 40 columns are log-scaled (`sign·log1p`, except shares, ratios and the bank-size bin) and standardised with means and standard deviations fitted on the TRAIN learning rows only. An empty value becomes 0, with its flag set to 1. An account with no row on day D (not active) gets all zeros.
- **Kept for filtering and time-aware sampling only, never an input:** `edge_time`, the minute of each transfer, counted from Sep 1 00:00.

**Tiny example.** Account 7 is scored on Sep 5.
- Its neighbours are the accounts it traded with from 00:00 Sep 3 up to 23:59 Sep 5.
- A $1,200 ACH transfer to account 9 on Sep 4 becomes the edge 7 → 9 with inputs `[7.09, ACH = 1, other formats 0, self 0, age 1]`.
- Account 7's node inputs are its Sep 5 tree row, scaled. A Sep 6 transfer is never in this graph.

## Never inputs

Node, account and bank ids; `is_hub`; typology and every reporting tag; the label; neighbours' labels; the raw laundering flag (both copies, `transactions.is_laundering` and `transaction_labels.label`); hour of day (Day 7: the time zone is unverified); currency (the tree never got it either); `edge_time`.

`bank_size_bin` is one of the 40 approved tree columns (Day 7). It is not a bank id and stays.

## Which rows carry a label (seeds)

The seeds are exactly the tree's learning rows: `model.learning_rows`, Sep 3-6, the 15 hubs left out.

| Seed rows | Positive | Sep 3 | Sep 4 | Sep 5 | Sep 6 |
|---|---|---|---|---|---|
| 743,830 | 2,800 | 147,062 | 147,142 | 225,025 | 224,601 |

Their checksum equals the tree's learning rows (`docs/graph_manifest.json`, `seeds`).

**Hubs (5a).** Hubs stay in the graph as neighbours, with their own inputs, but are never seeds. They are scored and reported like the tree's hubs. In Sep 1-6 the busiest hub made 101,368 transfers to other accounts (14,230 different receivers); the next made 61,947 (8,846 receivers). Across all receiving accounts, 99% receive at most 31 transfers (self-transfers left out). Whether to cap how many of a hub's neighbours are sampled or aggregated (5c) was decided on Day 13 as 4a: the neighbour budget is the cap in the sampled path, no transfer is deleted, and in the full-batch path a hub hears from every transfer (stated, not capped). Numbers and tests: `docs/sampling_definition.md`.

## Sizes (TRAIN and validation, measured)

| Scored day | Edges in the 3-day window | Edges in the growing graph |
|---|---|---|
| Sep 3 | 2,076,752 | 2,076,752 |
| Sep 4 | 1,169,261 | 2,284,182 |
| Sep 5 | 897,462 | 2,766,832 |
| Sep 6 | 1,172,169 | 3,248,921 |
| Sep 7 (validation) | 1,447,490 | 3,731,672 |
| Sep 8 (validation) | 1,447,613 | 4,214,445 |

The saved edge files hold 3,248,921 TRAIN transfers (552,386 self-transfers) and 965,524 validation transfers. Validation days use TRAIN transfers as their history (D-2 and D-1), which are all earlier than D.

## Leakage checks

Each check runs on toy data with transfers at 23:59, 00:00 and 00:01 around midnight. Each was proved by a planted bug that made it fail (Day 12, all 10 caught):

| Check | What it proves | Planted bug (caught) |
|---|---|---|
| T1 cut-off | No edge after the end of D; 23:59 on D is in, 00:00 on D+1 is out | `t <= next midnight` |
| T2 delete the future | Deleting every later transfer changes nothing | window computed from the latest timestamp |
| T3 message passing | A random-weight 2-layer GNN gives identical outputs for the seeds when future transfers and future rows are added | time filter skipped |
| T4 window | Transfers before D-2 are left out | window starts at D-3 |
| T5 allowed inputs | Extra columns (is_hub, label, typology, bank) never reach x; missing feature columns stop the build | `is_hub` added to x |
| T6 labels never inputs | Flipping every label **and** the raw laundering flag leaves x, edges and edge inputs byte-identical; the edge SQL never selects the flag | the seed label written into x; the flag smuggled in as `self_transfer`; the flag as an extra edge column |
| T7 TRAIN-only scaling | Fitting the scaling on any row outside Sep 3-6 is refused | the guard removed |
| T8 same learning rows | Seeds are the tree's learning rows (no hubs, no Sep 1-2) | hub seeds kept |
| T9 locked parts | Test and stress edges are refused before anything is read | (existing guard, re-checked) |

**On the real data** (`scripts/build_graph.py`, all pass):
- T1/T4: for each day from Sep 3 to Sep 8, the window matches a second rule written with calendar dates instead of minutes.
- T2: deleting later transfers leaves every window identical.
- T8: the seeds' checksum equals the tree's learning rows.

## What this graph does NOT allow us to claim

- **Not comparable with published AMLworld results.** Published GNN results on AMLworld (for example the Multi-GNN papers) classify **transactions** and report minority-class F1 on transactions. MuleWatch scores **account-days** ("was this account involved in laundering today?"), on its own time split and label rule. The numbers measure different things and must not be set side by side as a ranking (CLAUDE.md rule 6). Classifying transactions and rolling them up to accounts is a possible Day 16 ablation, not the main model.
- Evaluated on a public synthetic benchmark only.
- Accounts that were not active on D carry no inputs of their own (all zeros), even if they were active the day before. Their history reaches the model only through the edges of the window.
- Random-graph memory figures (Day 11) do not reflect hubs; the real-graph figures are in `docs/gnn_memory.md`.
