# Why GNN training used more and more memory

Measured 2026-12-24 on the laptop, HI-Medium Sep 3-8. Nothing about the model changed.

**The problem.** Training three models in one run grew from about 6 to 10 GB of memory over 2.5 hours (`data/hi_medium/overnight.log.memory.csv`, not in git) and started low again in a new process.

**In plain words.** While the graphics card works, a helper prepares the next batches. We hired a new helper for every day of data. Each helper brought 13 assistants, and when it left, the assistants stayed in the building, for good.

**Finding it.** The same six days, loaded five times in a row, 25 batches a day, without the graphics card:

| What runs | Threads after round 1 / 5 | Memory after round 1 / 5 |
|---|---|---|
| Only loading the days | 59 / 59 | 3,261 / 3,261 MB |
| Loading and making batches | 78 / 78 | 3,591 / 3,625 MB |
| The same with a new helper thread per day | 156 / 469 | 3,829 / 4,009 MB |
| **The same with one helper that stays** | 92 / 92 | 3,624 / 3,643 MB |

A thread that uses PyTorch gets its own pool of processor threads, and that pool is not closed when the thread ends.

**A second, smaller cause.** After the first scoring, the last set-up day stayed in memory for the rest of the run, about 0.8 GB.

**The fix** (`gnn_dev._Helper`, `DiskGraphs.let_go`, tests first): one helper thread for the whole run, which forgets each finished day, and the set-up day is let go after scoring.

**Same model?** Yes: `scripts/hi_medium_gnn.py check-small` gives the same batches and the logged scores on HI-Small (Sep 5 0.201782, Sep 6 0.452466). Four real training epochs on HI-Medium with the fix: 5.7 GB after the first and 5.6 GB after the last, 91 and 90 threads.
