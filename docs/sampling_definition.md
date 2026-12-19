# Sampling definition (Day 13)

Decided by Zayyan on 2026-12-19 as 1a, 2a, 3b, 4a, 5a, 6a, with conditions (listed at the end). Code: `src/mulewatch/sampling.py`. Tests: `tests/test_sampling.py` (S1-S10), `tests/test_check_sampling.py`. Real-data checks and measurements: `scripts/check_sampling.py`, results in `docs/results/sampling_checks.csv` (totals only). The graph itself is defined in `docs/graph_definition.md` (Day 12).

## In plain words

A GNN that learns in mini-batches does not look at the whole graph at once. For a group of seed accounts it picks some of their transfers, then some transfers of those neighbours, and learns from that small piece. This is **neighbour sampling**. The **neighbour budget** is how many transfers an account may hear from per step.

Day 13 makes sure that this piece can never contain a transfer from after the scored day, and proves it with tests that each catch a planted bug.

## The rules

- **Where the cut-off is enforced (1a).** Sampling happens only inside the day-D graph of Day 12, which holds the transfers from 00:00 on D-2 up to, not including, 00:00 on D+1. On top of that, every batch is checked again: each edge time must lie in that range, or the run stops with `LeakError`. The check runs on the whole graph and on every sampled batch, in both paths.
- **The cut-off is the end of day D (2a).** This is the same rule as the tree's columns and the "detect today" label. A path whose second step is later than its first step is allowed, as long as both steps are inside the window. Time-respecting paths are a possible Day 16 ablation.
- **Both directions, each with its own budget (3b).** There are two edge types over the same transfers:
  - `sends` (payer to payee): an account hears from the accounts that paid it;
  - `rev_sends` (the same transfers flipped): an account hears from the accounts it paid.

  The direction is an edge type, never an input column. A self-transfer appears once in each type.
- **The budget is the hub cap (4a).** In a sampled batch no account hears from more than k transfers per direction per step. No transfer is deleted. In the full-batch path a hub hears from every transfer; this is stated here and not capped.
- **Labels never live inside the graph.** The graph object holds node inputs, edges, edge inputs and edge times only. The labels sit next to it, and each batch looks up the labels of its own seeds (`Batch.y`), so no neighbour can carry a label into the model.
- **Only seed rows are scored or learned from.** These are the first `batch_size` rows of a sampled batch, or the seed ids in the full batch. A hub can never be a seed: `day_graph` refuses one.
- **One sampler at a time.** The sampler draws from torch's single global random state, so the same seed gives the same batches (S9) only when one sampler runs at a time. Measured on Sep 4: two samplers run interleaved on the same graph agree on their first batch, then differ. Training and checks therefore never interleave two samplers.

## Two paths, side by side

The full-batch path (`full_batch`) and the sampled path (`sampled_batches`) both stay working and both pass the same leakage tests. Days 14-15 choose the main setting; neither path is dropped silently.

Measured with the probe GNN, which has random weights and is not the Day 14 model:
- GINE layers, one per direction, summed;
- width 64, 2 layers;
- one training step = forward, backward and an optimiser step, on dummy all-zero targets, so no label is read;
- 2,048 seeds per sampled batch;
- median of 3 timed passes after one warm-up pass;
- 6,018 MiB of GPU memory free at the start.

| Scored day (window edges) | Path | Precision | Peak GPU memory | One pass over all seeds | Steps per pass | Seeds per second |
|---|---|---|---|---|---|---|
| Sep 3 (2,076,752, the largest) | full batch | mixed | 3,991 MiB | 0.164 s | 1 | 897,428 |
| Sep 3 | full batch | fp32 | 4,985 MiB | 0.194 s | 1 | 757,351 |
| Sep 3 | sampled, budget 10 | mixed | 556 MiB | 3.145 s | 72 | 46,766 |
| Sep 3 | sampled, budget 25 | mixed | 599 MiB | 3.108 s | 72 | 47,323 |
| Sep 6 (1,172,169) | full batch | mixed | 2,637 MiB | 0.119 s | 1 | 1,888,978 |
| Sep 6 | full batch | fp32 | 3,319 MiB | 0.136 s | 1 | 1,653,824 |
| Sep 6 | sampled, budget 10 | mixed | 382 MiB | 3.784 s | 110 | 59,354 |
| Sep 6 | sampled, budget 25 | mixed | 399 MiB | 3.940 s | 110 | 57,007 |

**Is sampling needed as the main setting?** Not for memory. The full batch fits on the largest window: 3,991 MiB in mixed precision and 4,985 MiB in fp32, both below the 6,500 MiB line above which a peak does not count as a fit (`docs/gnn_memory.md`).

The paths differ in other ways:
- **Updates:** the full batch makes 1 update per day graph, the sampled path 72 to 110.
- **Time per pass:** the full batch is about 20 times faster per pass.
- **Hubs:** only the sampled path caps them.

These trade-offs, and whether the uncapped hub sum hurts learning, are for Days 14-15 to decide with measured training runs. Budget 25 costs almost nothing more than budget 10 (599 against 556 MiB, about 3.1 s either way on Sep 3), because real neighbourhoods are small.

## PyG's own time-aware sampling (read and probed, not used)

Read from the installed source (torch_geometric 2.8.1 `sampler/neighbor_sampler.py`, `loader/neighbor_loader.py`, pyg_lib 0.10.0 `sampler/__init__.py`). The pyg_lib C++ source is not installed, only the compiled library, so the behaviour was also probed on toy data:
- **Inclusive boundary.** The docstrings say edges are kept when their timestamp is "earlier or equal" to the seed's time.
- **The midnight probe.**
  - With the seed time set to 00:00 on D+1, a transfer at exactly 00:00 on D+1 was **kept**. That breaks the midnight rule (it belongs to D+1).
  - With the seed time 23:59 on D, it was dropped, and 23:59 on D was kept.
  - A transfer at 00:30 on D+1, two steps away, was dropped. The second step is compared with the seed's time too, not with the first step's time.
- **No lower bound.** There is only an upper bound, so the window's start (00:00 on D-2) would not be enforced.
- **Edge-level time support.** It needs a recent pyg_lib; it is available here (`WITH_EDGE_TIME_NEIGHBOR_SAMPLE` is True).

**If this is ever used:**
- the seed time must be 23:59 on D, never midnight;
- the window's lower bound must still come from the day graph;
- the batch time check must stay.

Under 1a it is not used in code.

## Leakage tests (toy data with transfers at 23:59, 00:00 and 00:01 around midnight)

Every test was proved by a planted bug that made it fail: 17 planted bugs, all caught, on 2026-12-19. Each bug was put into a copy of `sampling.py`, the named test was run, and the file was restored and its checksum checked. The full and sampled paths run the same tests where a test applies to both.

| Test | Paths | What it proves | Planted bug (caught) |
|---|---|---|---|
| S1 cut-off | both | every edge is inside [00:00 D-2, 00:00 D+1); an edge at 00:00 on D+1 or at 23:59 on D-3 stops the run; 23:59 on D is allowed | the guard allowing `t <= next midnight`; the window ending a day late; the lower edge not checked |
| S2 delete the future | both | adding later transfers and later feature rows leaves every batch byte-identical | reverse edges built from the whole edge table, once with the guard on and once with every guard off |
| S3 message passing | both | a random-weight 2-layer GNN gives identical seed outputs with and without future data | node inputs taken from the latest feature day |
| S4 sampling = whole graph | bridge | taking every neighbour gives the same seed outputs as the full batch (relative error at most 1e-5), on the toy graph and on a hub with 30 payers | "take all" silently capped at 5 |
| S5 both directions | sampled + full | an account that only pays still hears from its payee; `rev_sends` is exactly `sends` flipped | reverse type not flipped; reverse type dropped |
| S6 labels never inputs | both | flipping every label and the raw laundering flag leaves every batch byte-identical; no `y` or `label` anywhere in the graph; each seed gets its own label | labels attached to every node; the seed label written into the node inputs |
| S7 seeds only | both | the scored rows are exactly the seeds; a hub seed is refused | loss over every sampled node; hub seed kept |
| S8 hub cap | sampled | no account hears from more than k transfers per direction (k = 1, 3, 7); the hub hears exactly k of its 30 payers. Full batch: the hub hears all 31, stated | budget switched off |
| S9 reproducible | sampled | the same seed gives the same batches; another seed differs | sampler not seeded |
| S10 locked parts | both | test and stress are refused before anything is read | lock check removed (planted so that it can never read data or write the unlock log) |
| coverage | - | budget coverage counted by hand | every transfer counted as kept |

The Day 12 tests T1-T9 (`tests/test_graph.py`) still pass and cover the graph under both paths.

## Real-data checks (TRAIN Sep 3-6 only, option 6a)

Validation is read 0 times on Day 13. No label is read: the seeds are each day's non-hub feature rows. Their checksum equals the Day 12 seed checksum (743,830 rows, `docs/graph_manifest.json`), so they are the tree's learning rows. All 21 checks pass (`real_checks` in the CSV):

| Scored day | Edges per type | Seeds | Sampled batches (budget 10) | Guard, full and every batch | Every seed in exactly one batch | Full graph identical without the future | First 3 sampled batches identical without the future |
|---|---|---|---|---|---|---|---|
| Sep 3 | 2,076,752 | 147,062 | 72 | pass | yes | yes | yes |
| Sep 4 | 1,169,261 | 147,142 | 72 | pass | yes | yes | yes |
| Sep 5 | 897,462 | 225,025 | 110 | pass | yes | yes | yes |
| Sep 6 | 1,172,169 | 224,601 | 110 | pass | yes | yes | yes |

The first run of the check script failed the last column on every day. The cause was the check itself: it ran the two samplers interleaved (see "One sampler at a time"). Run one after the other, the batches are identical. The check was fixed to do that.

## Hubs (5c, decided as 4a)

Measured per 3-day window. Degree here = transfers in and out, self-transfers left out:

| Scored day | Transfers | Touching a hub | Busiest hub | Quietest hub | Highest non-hub | Non-hub 99.99th percentile | Seeds next to a hub |
|---|---|---|---|---|---|---|---|
| Sep 3 | 2,076,752 | 152,590 | 57,151 | 2,168 | 96 | 77.5 | 23,206 of 147,062 |
| Sep 4 | 1,169,261 | 111,692 | 41,784 | 1,572 | 84 | 66 | 20,637 of 147,142 |
| Sep 5 | 897,462 | 89,498 | 33,541 | 1,276 | 82 | 66 | 24,695 of 225,025 |
| Sep 6 | 1,172,169 | 119,338 | 44,762 | 1,715 | 88 | 72 | 24,695 of 224,601 |

- **Only the hubs are above 100 on this measure.** In every window the 15 hubs are the only accounts with more than 100 transfers. Per direction, counting self-transfers as the sampler does, a non-hub can reach up to 111, so the clean line at 100 holds only for the measure in this table. Even so, the quietest hub (1,276 to 2,168) has more than 13 times the transfers of the busiest non-hub (82 to 96).
- **Hubs only pay out from Sep 3 on.** They receive 1,471 and 1,421 transfers in the Sep 3 and Sep 4 windows, which reach back to Sep 1-2, and none in the Sep 5 and Sep 6 windows.
- **Why Sep 5 and Sep 6 give the same 24,695 (resolved).** The hubs repeat a daily schedule, counted per calendar day in `hub_partners_by_day`:
  - Saturday Sep 3 and Sunday Sep 4 have the same 10,129 partner accounts and the same 19,886 hub transfers.
  - Monday Sep 5 and Tuesday Sep 6 have the same 24,695 partners and the same 49,726 hub transfers.
  - The weekend set lies inside the weekday set.

  So the union over the Sep 3-5 window and the union over the Sep 4-6 window are both the weekday set of 24,695. Every one of them is active on D, because each trades with a hub that day. The busiest hub's 9,220 distinct partners repeat for the same reason. Two independent computations (DuckDB, then pandas) gave the same values. This looks like a simulator habit, like a recurring payroll run. It is reported as a property of the synthetic data, not a claim about real banks.
- **Decision 4a.** With sampling, a hub passes on at most k of its transfers per direction per step. At budget 25 the 15 hubs together are heard through at most 375 of the 89,498 to 151,119 transfers they made per window. In the full batch, a hub sums every transfer: up to 56,606 in one direction on Sep 3. This matters for layers that add up messages, such as GIN, given the Day 10 fragility finding. It is a Day 14-15 question, not hidden.

## Neighbour budget (5a): coverage on TRAIN, and the proposed default

These counts are transfers, not distinct partners, because the sampler picks transfers. Ranges are over Sep 3-6, for non-hub accounts:

| Budget per direction per step | Hears from payers: accounts complete | transfers kept | Hears from payees: accounts complete | transfers kept |
|---|---|---|---|---|
| 5 | 42.0% to 63.7% | 63.3% to 75.2% | 46.7% to 80.8% | 50.2% to 58.4% |
| 10 | 87.7% to 94.6% | 92.0% to 95.9% | 77.3% to 90.2% | 74.7% to 80.7% |
| 15 | 98.2% to 99.4% | 98.7% to 99.1% | 87.7% to 94.7% | 86.6% to 91.2% |
| 25 | 99.9% to 99.9% | 99.6% to 99.8% | 96.5% to 98.5% | 95.6% to 98.1% |

"Accounts complete" means the account hears from all of its transfers in that direction. At budget 25, between 185 and 258 non-hub accounts per window have more paying transfers than the budget, and between 2,200 and 8,485 have more paid transfers.

**Decided by Zayyan on 2026-12-19: 25 per direction per step, for both steps.** Fixed in `docs/gnn_neighbour_budget.json` and `sampling.NEIGHBOUR_BUDGET` before any GNN validation try (0 used).
- **Coverage:** almost every non-hub account is heard in full.
- **Cost:** no measurable extra memory or time against 10.
- **Hubs:** still capped at 25.

The budget is a tunable: the default is written into the frozen GNN try list before any validation try, and any change made after a validation read counts as one of the 8 GNN validation tries, logged in `docs/validation_use_log.md`.

## Conditions from Zayyan (2026-12-19)

- PyG's temporal sampling was read and probed (above), not used in code.
- The Sep 5 / Sep 6 identical counts were resolved before any number went into these docs (above).
- The full-batch path stays working next to sampling under the same tests; the main setting is chosen on Days 14-15.
- The neighbour budget is a tunable (above).
- Every test S1-S10 has a planted bug that made it fail, S4 included.
- Local commits only, no push. Test and stress stay locked; `docs/test_unlock_log.md` has 0 entries; the frozen model, manifests and split are unchanged.

## What this does NOT allow us to claim

- Evaluated on a public synthetic benchmark only. The hub schedule is a property of the simulator.
- The memory and time figures come from a probe GNN with random weights. The Day 14-15 model will differ, and Day 17 re-measures it.
- Each measured setting is one run (median of 3 passes); times on a shared Windows desktop vary.
