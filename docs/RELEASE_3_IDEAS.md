# Ideas for release 3

**Ranked 2026-12-24** in the approved plan, best first: 4, a second look at partners (new), 1 with full weeks from HI-Large, 3, 2. Idea 5 (cases) is the most useful one for an investigator. Definitions and drop rules are in [TASKS.md](TASKS.md).

Nothing here is part of release 2. Every idea changes a model or the question, so it needs its own days or data that no model choice has seen. Links were read as search summaries on 2026-12-23; read the paper before building anything.

| # | Idea | Why it might help | What would count against it |
|---|---|---|---|
| 1 | **Labels that arrive late.** Train as if a laundering label is known only 1, 3 or more days after the transfer | Today the models use labels up to the day before scoring. A real investigation takes much longer (audit finding 14). A 2026 [preprint](https://www.preprints.org/manuscript/202610.1810) on a different synthetic dataset reports that features built on past labels lose most of their value when labels are late | Only 16 usable days in HI-Medium, so only short delays can be tested |
| 2 | **Pattern columns for the tree** (cycles, scatter-gather) | The [Graph Feature Preprocessor](https://arxiv.org/abs/2402.08593) paper adds mined patterns to boosted trees. MuleWatch's partner columns look one step away only | Scores there are per transfer and use other splits: no comparison of numbers. Columns could learn the simulator's habits |
| 3 | **Edge numbering and ego marks for the GNN** | [Egressy et al., AAAI 2024](https://ojs.aaai.org/index.php/AAAI/article/view/29069): with reverse messages (already used here), port numbers and ego marks, a GNN can in theory find any directed pattern | More memory on an 8 GB card; release 1's ablations showed no clear gain from a bigger GNN |
| 4 | **Average of the tree and the GNN** | They may find different accounts | Must be frozen as its own recipe before any test day is opened |
| 5 | **One case per ring instead of one alert per account** | An investigator works on groups. It may also cut repeated alerts for laundering already under way | Needs a new way of counting, with its own definition written first |
| 6 | **Cut-off by daily budget instead of a fixed score** | Fixed cut-offs moved badly between days in release 1 (1,609 accounts flagged on Sep 9, 477 on Sep 10) | F1 would then depend on the budget chosen |
| 7 | **Second look on the partner tree alone** (added 2026-12-24) | +0.031 on the set-up days with fewer false alerts next to big accounts, and no graphics card ([results](release3_setup.md)) | Found after the HI-Large list was committed, so it needs its own fresh days; the same idea on top of the average was dropped |
| 8 | **Columns or learning days for month ends** (added 2026-12-24) | On Aug 31 in HI-Large 1.58M accounts are active instead of 0.9M, and the partner tree falls to 0.17 ([results](release3_dev.md)) | Found during development, after the HI-Large list was committed. Development has only one month end, so any fix would be fitted to one day |

Not ideas for release 3: more tuning on HI-Small, SMOTE, a bigger language model.
