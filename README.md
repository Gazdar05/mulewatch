# MuleWatch

Finds accounts involved in money laundering in a public synthetic benchmark (IBM AMLworld). It compares a tree model with a graph neural network, serves the scores on your own computer, and has a small assistant whose numbers are checked by code.

**Evaluated on a public synthetic benchmark.** It says nothing about real banks and is not meant for real decisions.

## Results

Each model ranks every active account, every day. Three recipes were fixed in writing, then a new dataset (HI-Medium) was downloaded. Its test days were opened once, after everything was frozen.

| Model | Test PR-AUC (95% range) | Mon Sep 12 | Tue Sep 13 | Wed Sep 14 | Thu Sep 15 | Fri Sep 16 | Precision / recall at 50 alerts per 10,000 accounts | F1 |
|---|---|---|---|---|---|---|---|---|
| Tree with partner columns | 0.579 (0.557-0.602) | 0.597 | 0.639 | 0.632 | 0.618 | 0.410 | 0.43 / 0.58 | 0.577 |
| Graph neural network | 0.569 (0.546-0.591) | 0.529 | 0.661 | 0.655 | 0.638 | 0.360 | 0.42 / 0.57 | 0.549 |
| Repaired tree | 0.496 (0.475-0.517) | 0.491 | 0.561 | 0.554 | 0.538 | 0.335 | 0.38 / 0.51 | 0.495 |

PR-AUC says how well the positives are ranked above the rest. Guessing scores about 0.004, because only about 0.4% of the rows are positive. Each number is the average of three training runs.

- **The headline is the tree with partner columns.** Telling a tree about an account's trading partners helps on all five days: +0.083 (+0.079 to +0.087).
- **The graph network does not beat it.** Difference -0.010 (-0.015 to -0.006), so by the rule fixed beforehand "the tree is clearly higher". It is slightly better on three days and worse on Monday and Friday.
- **What it finds:** 91% of the accounts in rings that were already running, 86% in rings that began that day, and 9% of those without a named pattern. That last group is 39% of all positives, so much laundering is missed.
- **Fridays are weak.** The models learned from six days without a Friday.
- **The question assistant** (keyword rules, code writes every number) understood 15 of 20 outside questions and 54 of 60 of our own. The goal was 90%, so it is missed. [All mistakes](docs/investigator_v2.md).
- **One leak check failed as written** and stays on record: its limit was set too low. We found no sign of leakage.

Details, all runs and limits: [model card](docs/model_card_v3.md). Rules: [recipe](docs/hi_medium_recipe.md).

## Earlier results (release 1)

A first version on the smaller HI-Small data. Its test days (Sep 9-10) were also opened once. Its scores cannot be compared with the table above, because the data is different.

| Model | Test PR-AUC (95% range) | Sep 9 | Sep 10 | Precision at 100 alerts a day | F1 |
|---|---|---|---|---|---|
| Graph neural network | 0.403 (0.380-0.426) | 0.338 | 0.548 | 0.985 | 0.380 |
| Tree v2 | 0.368 (0.344-0.390) | 0.273 | 0.496 | 0.930 | 0.417 |
| Tree v1 | 0.283 (0.263-0.306) | 0.181 | 0.461 | 0.855 | 0.327 |

**What an audit found afterwards (2026-12-22)**

- Both trees had a setup fault, so the GNN's lead does not show that a graph network is needed. The fair rematch is the table above, and there the tree is higher.
- About 160 of the GNN's 197 correct alerts at 100 a day belong to laundering that began before the test days.
- No model finds laundering without a named pattern at 100 alerts a day (0 of 648), and almost none that is not paid by ACH.
- The assistant answered **16 of 20** held-out questions correctly. This was first published as 17: the grading code had accepted one wrong answer.

Details: [release 1 model card](docs/model_card_v2.md).

## How it works

1. Transfers go into DuckDB. The days are split in time order, and features use only the past.
2. A LightGBM tree and a graph neural network (PyTorch Geometric) score each account for each day.
3. A FastAPI service gives alerts, scores and reasons. It listens on this computer only.
4. An assistant answers questions about the alerts. In release 1 a small local model (LangGraph, Ollama) wrote the text and code checked every number. In the new version the question only becomes a request, and code writes the whole answer.

## Run it

You need Python 3.11 or newer. The tests need no data:

```
pip install -e ".[dev,service]"
pytest
```

To try the service on made-up data, without any download:

```
python scripts/make_toy_root.py toy
python scripts/serve.py --root toy
```

Then open `http://127.0.0.1:8000/ask?q=top 3 on Sep 7`, or `http://127.0.0.1:8000/docs` for every route. It answers this computer only.

To rebuild the results, download `HI-Small_Trans.csv` and `HI-Small_Patterns.txt` from [Kaggle](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml) into `data/raw/`, then run these in order:

```
python scripts/validate_hi_small.py data/raw/HI-Small_Trans.csv data/raw/HI-Small_Patterns.txt
python scripts/build_splits.py
python scripts/build_features.py
python scripts/build_graph.py
```

Each training script (`train_tree.py`, `train_tree_v2.py`, `train_gnn.py`) lists its own steps at the top. The GNN needs an NVIDIA card with 8 GB; its install steps are in `pyproject.toml`.

## Read more

- [Interactive explainer](docs/explainer/index.html), written for first-year students (download the folder and open the page)
- [Decisions](docs/DECISIONS.md) and [open work](docs/TASKS.md)
- [Data card](docs/data_card.md)

## Credits and licences

The code is under the [MIT licence](LICENSE). The data is not included and keeps its own licence, CDLA-Sharing-1.0: IBM AMLworld (Altman et al., arXiv:2306.16424).

Built with Claude Code as a coding assistant. I made the design decisions (labels, split, metrics) and reviewed each step.
