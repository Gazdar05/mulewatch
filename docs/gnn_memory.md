# GNN memory on this GPU (Day 11)

Measured by `scripts/measure_gnn_memory.py` on random graphs of the real size
(515,088 nodes; no data read). One process per setting. `peak` is the most
memory PyTorch allocated; `reserved` adds its cache. The CUDA context itself (a few hundred MiB)
is in neither. `estimate` is the rough arithmetic of src/mulewatch/gnn_memory.py (full-batch
training only). Sampled: 3 steps of 2,048 seed nodes, 25 neighbours a layer.

| Setting | Status | Peak MiB | Reserved MiB | Estimate MiB | Free before | Seconds |
|---|---|---|---|---|---|---|
| full-train-sep1-6-h32-l2-fp32-d1 | ok | 3056.6 | 3138.0 | 3083.3 | 6751 | 0.65 |
| full-train-sep1-6-h32-l2-fp32-d2 | ok | 4936.5 | 5400.0 | 5462.9 | 6644 | 0.68 |
| full-train-sep1-6-h32-l2-amp-d1 | ok | 2011.6 | 2260.0 | 1704.9 | 6699 | 0.53 |
| full-train-sep1-6-h32-l2-amp-d2 | ok | 3139.8 | 3332.0 | 2894.7 | 6723 | 0.63 |
| full-train-sep1-6-h32-l3-fp32-d1 | ok | 3889.7 | 4332.0 | 4461.7 | 6779 | 0.55 |
| full-train-sep1-6-h32-l3-fp32-d2 | ok | 6539.9 | 6992.0 | 8031.1 | 6719 | 1.97 |
| full-train-sep1-6-h32-l3-amp-d1 | ok | 2453.5 | 2660.0 | 2394.1 | 6699 | 0.49 |
| full-train-sep1-6-h32-l3-amp-d2 | ok | 3991.7 | 4132.0 | 4178.8 | 6949 | 0.68 |
| full-train-sep1-6-h64-l2-fp32-d1 | ok | 5232.3 | 5576.0 | 5840.2 | 6976 | 0.62 |
| full-train-sep1-6-h64-l2-fp32-d2 | ok | 8221.7 | 9024.0 | 10599.3 | 6954 | 4.26 |
| full-train-sep1-6-h64-l2-amp-d1 | ok | 3097.5 | 3280.0 | 3083.3 | 7229 | 0.64 |
| full-train-sep1-6-h64-l2-amp-d2 | ok | 4779.2 | 5144.0 | 5462.9 | 7245 | 0.74 |
| full-train-sep1-6-h64-l3-fp32-d1 | ok | 6651.4 | 7164.0 | 8597.0 | 7211 | 0.83 |
| full-train-sep1-6-h64-l3-fp32-d2 | ok | 10934.3 | 11406.0 | 15735.7 | 7384 | 6.62 |
| full-train-sep1-6-h64-l3-amp-d1 | ok | 3831.5 | 4076.0 | 4461.7 | 7362 | 0.74 |
| full-train-sep1-6-h64-l3-amp-d2 | ok | 6184.4 | 6736.0 | 8031.1 | 7361 | 0.88 |
| full-train-sep1-6-h128-l2-fp32-d1 | ok | 9571.7 | 10466.0 | 11353.8 | 7356 | 4.38 |
| full-train-sep1-6-h128-l2-fp32-d2 | oom | 13188.7 | 13914.0 | 20872.2 | 7613 | 7.64 |
| full-train-sep1-6-h128-l2-amp-d1 | ok | 5273.4 | 5718.0 | 5840.2 | 7507 | 0.72 |
| full-train-sep1-6-h128-l2-amp-d2 | ok | 8064.9 | 8372.0 | 10599.3 | 7511 | 1.45 |
| full-train-sep1-6-h128-l3-fp32-d1 | ok | 12160.6 | 13644.0 | 16867.5 | 7484 | 5.47 |
| full-train-sep1-6-h128-l3-fp32-d2 | oom | 13189.0 | 13914.0 | 31145.0 | 7497 | 5.35 |
| full-train-sep1-6-h128-l3-amp-d1 | ok | 6593.6 | 7306.0 | 8597.0 | 7507 | 0.75 |
| full-train-sep1-6-h128-l3-amp-d2 | ok | 10579.5 | 11548.0 | 15735.7 | 7507 | 3.61 |
| full-score-sep1-8-h64-l2-fp32-d2 | ok | 5517.1 | 6480.0 |  | 7523 | 0.62 |
| full-score-sep1-8-h64-l2-amp-d2 | ok | 3334.1 | 3984.0 |  | 7519 | 0.63 |
| full-score-sep1-8-h64-l3-fp32-d2 | ok | 5517.2 | 6480.0 |  | 7490 | 0.7 |
| full-score-sep1-8-h64-l3-amp-d2 | ok | 3334.2 | 3984.0 |  | 7523 | 0.62 |
| full-score-sep1-8-h128-l2-fp32-d2 | ok | 9885.6 | 11746.0 |  | 7483 | 4.98 |
| full-score-sep1-8-h128-l2-amp-d2 | ok | 5518.5 | 5586.0 |  | 7473 | 0.65 |
| full-score-sep1-8-h128-l3-fp32-d2 | ok | 9885.9 | 11746.0 |  | 7479 | 6.7 |
| full-score-sep1-8-h128-l3-amp-d2 | ok | 5518.9 | 5588.0 |  | 7489 | 0.77 |
| full-score-sep1-10-h64-l2-fp32-d2 | ok | 6574.7 | 7742.0 |  | 7534 | 0.91 |
| full-score-sep1-10-h64-l2-amp-d2 | ok | 3968.6 | 4736.0 |  | 7526 | 0.62 |
| full-score-sep1-10-h64-l3-fp32-d2 | ok | 6575.1 | 7742.0 |  | 7493 | 1.22 |
| full-score-sep1-10-h64-l3-amp-d2 | ok | 3969.3 | 4736.0 |  | 7488 | 0.69 |
| full-score-sep1-10-h128-l2-fp32-d2 | ok | 11787.1 | 14068.0 |  | 7498 | 8.92 |
| full-score-sep1-10-h128-l2-amp-d2 | ok | 6575.7 | 6658.0 |  | 7471 | 0.81 |
| full-score-sep1-10-h128-l3-fp32-d2 | ok | 11787.4 | 14068.0 |  | 7500 | 11.61 |
| full-score-sep1-10-h128-l3-amp-d2 | ok | 6576.1 | 6660.0 |  | 7509 | 0.93 |
| sampled-train-sep1-6-h64-l2-fp32-d2 | ok | 1120.8 | 1340.0 |  | 7508 | 0.94 |
| sampled-train-sep1-6-h64-l2-amp-d2 | ok | 717.6 | 860.0 |  | 7531 | 0.99 |
| sampled-train-sep1-6-h64-l3-fp32-d2 | ok | 6533.1 | 10928.0 |  | 7468 | 10.67 |
| sampled-train-sep1-6-h64-l3-amp-d2 | ok | 3716.4 | 6270.0 |  | 7433 | 2.52 |
| sampled-train-sep1-6-h128-l2-fp32-d2 | ok | 2032.9 | 2412.0 |  | 7368 | 0.93 |
| sampled-train-sep1-6-h128-l2-amp-d2 | ok | 1236.4 | 1474.0 |  | 7331 | 1.15 |
| sampled-train-sep1-6-h128-l3-fp32-d2 | ok | 11839.2 | 14704.0 |  | 7062 | 37.39 |
| sampled-train-sep1-6-h128-l3-amp-d2 | ok | 6368.5 | 9386.0 |  | 7470 | 4.63 |

## How to read this (written by hand after the run)

- **Real fit.** The GPU has 8,151 MiB and the Windows desktop uses about 1,100 MiB, so about 7,000 MiB is free; the CUDA context takes more. Rows with a peak above about 6,500 MiB are marked "ok" because they finished, but they ran by spilling into system memory (slow). Count them as NOT fitting. The two "oom" rows are the only ones that crashed.
- **Answer to the open item** (CLAUDE.md): on the learning graph (Sep 1-6, 3.25M edges), width 64, 2 layers, mixed precision, messages both ways: full batch 4.8 GB, sampled 0.7 GB. Both fit. Full batch in fp32 both ways at width 64 needs 8.2 GB and does not. Width 128 fits only in mixed precision with 2 layers one way, or sampled with 2 layers. Nothing is dropped or shrunk.
- **Scoring** Sep 1-10 (5.08M edges, no gradients), width 64, both ways: 6.6 GB in fp32 (borderline), 4.0 GB in mixed precision.
- **Sampling with 3 layers** and 25 neighbours a layer reaches most of the graph and uses 3.7 GB (width 64, mixed) to 11.8 GB (width 128, fp32): use fewer neighbours (for example 10) at 3 layers. Day 13 sets this.
- **Estimate against measurement.** The arithmetic was within about 15% for small settings and up to 2 times too high for the largest ones (it assumes every tensor is kept). Use it as an upper bound.
- **Limits.** Random graphs have no hubs and no structure, so real neighbour sampling sizes will differ. Each setting is one run: peaks are exact, times are single readings. Re-measure on the real Sep 1-6 graph on Day 12.

## Day 12: the real graph (Sep 1-6, with hubs)

Measured by `scripts/measure_gnn_memory.py --real`, one process per setting, all-zero targets (no label read). Graph: `src/mulewatch/graph.py` (51 node inputs, 10 edge inputs, messages both ways). Main setting: the 3-day window of Sep 3, the largest training window (2,076,752 transfers). Growing graph: every transfer up to Sep 6 (3,248,921). Sampled: 3 steps of 2,048 seed rows. Raw numbers: `docs/results/gnn_memory_real.csv`.

| Setting | Status | Peak MiB | Reserved MiB | Seed rows | Seconds |
|---|---|---|---|---|---|
| real-full-09-03-w3-h64-l2-fp32 | ok | 5399.5 | 5746.0 | 147062 | 0.93 |
| real-full-09-03-w3-h64-l2-amp | ok | 3089.0 | 3238.0 | 147062 | 0.82 |
| real-full-09-03-w3-h64-l3-fp32 | ok | 7266.2 | 7778.0 | 147062 | 2.8 |
| real-full-09-03-w3-h64-l3-amp | ok | 4054.1 | 4508.0 | 147062 | 0.9 |
| real-full-09-03-w3-h128-l2-fp32 | ok | 9948.7 | 10954.0 | 147062 | 12.31 |
| real-full-09-03-w3-h128-l2-amp | ok | 5370.6 | 5840.0 | 147062 | 1.02 |
| real-full-09-03-w3-h128-l3-fp32 | ok | 13456.4 | 14004.0 | 147062 | 24.41 |
| real-full-09-03-w3-h128-l3-amp | ok | 7158.4 | 7872.0 | 147062 | 8.57 |
| real-full-09-06-w6-h64-l2-fp32 | ok | 7797.3 | 8026.0 | 224601 | 2.35 |
| real-full-09-06-w6-h64-l2-amp | ok | 4439.4 | 4914.0 | 224601 | 0.94 |
| real-full-09-06-w6-h64-l3-fp32 | ok | 10361.2 | 11202.0 | 224601 | 9.97 |
| real-full-09-06-w6-h64-l3-amp | ok | 5772.0 | 6108.0 | 224601 | 0.99 |
| real-full-09-06-w6-h128-l2-fp32 | oom | 12764.3 | 13710.0 | 224601 | 14.83 |
| real-full-09-06-w6-h128-l2-amp | ok | 7724.1 | 8142.0 | 224601 | 2.26 |
| real-full-09-06-w6-h128-l3-fp32 | oom | 12764.6 | 13710.0 | 224601 | 9.84 |
| real-full-09-06-w6-h128-l3-amp | ok | 10164.3 | 10524.0 | 224601 | 9.71 |
| real-sampled-09-03-w3-h64-l2-fp32-f25x25 | ok | 280.8 | 304.0 | 147062 | 0.87 |
| real-sampled-09-03-w3-h64-l2-amp-f25x25 | ok | 188.6 | 206.0 | 147062 | 0.73 |
| real-sampled-09-03-w3-h64-l3-fp32-f10x10x10 | ok | 521.9 | 650.0 | 147062 | 0.81 |
| real-sampled-09-03-w3-h64-l3-amp-f10x10x10 | ok | 328.9 | 370.0 | 147062 | 0.78 |
| real-sampled-09-03-w3-h128-l2-fp32-f25x25 | ok | 475.8 | 706.0 | 147062 | 0.75 |
| real-sampled-09-03-w3-h128-l2-amp-f25x25 | ok | 287.1 | 356.0 | 147062 | 0.8 |
| real-sampled-09-03-w3-h128-l3-fp32-f10x10x10 | ok | 921.1 | 1166.0 | 147062 | 0.85 |
| real-sampled-09-03-w3-h128-l3-amp-f10x10x10 | ok | 522.5 | 660.0 | 147062 | 0.95 |

**How to read it (by hand):**

- **The main setting fits easily.** 3-day window, width 64, 2 layers, messages both ways: 3,089 MiB in mixed precision and 5,400 MiB in fp32. Width 128 with 2 layers in mixed precision: 5,371 MiB. Nothing needs to shrink.
- **Does not really fit** (peak above about 6,500 MiB: it spilled into system memory or ran out). 3-day window: width 64 with 3 layers in fp32 (7,266); width 128 in fp32 (9,949 and 13,456); width 128 with 3 layers in mixed precision (7,158). Growing graph: everything in fp32 at width 64 (7,797 and 10,361), width 128 in mixed precision (7,724 and 10,164), and width 128 in fp32, which ran out of memory twice.
- **The growing graph (Day 16 ablation)** fits at width 64 with 2 or 3 layers in mixed precision (4,439 and 5,772 MiB).
- **Sampling on the real graph is tiny:** 189 to 921 MiB. Real accounts have few partners in 3 days, so even 25 neighbours a step reaches few accounts. The Day 11 warning (3-layer sampling exploding) came from random graphs where every account has many partners; it does not happen here, though a hub inside a sampled neighbourhood is still capped only by the fan-out.
- **Real against random:** the real Sep 3 window at width 64, 2 layers, mixed precision, both ways (3,089 MiB on 2.08M transfers) is below the random 3.25M-transfer figure (4,779 MiB), as expected from fewer edges.
