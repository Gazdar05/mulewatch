# MuleWatch task list: lean build, days 1 to 10
Estimates are planning guesses (about 6 focused hours a day), not measurements.

## Phase 0: Setup
- Day 1: Repo + CLAUDE.md pushed to GitHub (public, MIT or similar after licence check). WSL2 + Python 3.11 venv. Kaggle account/API for the IBM AMLworld copy linked from the IBM repo. Download HI-Small (ask first). Load into DuckDB; validate columns, types, duplicates, timestamps. Exit test: row counts match the paper's table (about 5M transactions, about 515K accounts). GPU visibility is only needed later for Ollama.

## Phase 1: Understand the data
- Day 2: Schema, data dictionary, timestamp range, duplicates, currencies, banks. Write data card draft.
- Day 3: Laundering rate re-count. Define the account label rule (e.g. positive if it sends or receives a laundering transaction in the window). Check the patterns file if the download includes one.
- Day 4: Temporal split (train/validation/test), saved to disk. Fill docs/leakage_checklist.md.
- Day 5: Majority-class and simple rule-based scores. Metric module: PR-AUC, minority F1, precision/recall at alert budget K. Unit tests for metrics.

## Phase 2: Baseline (first half)
- Day 6: Features 1: in/out degree, counts and amounts in/out, in/out ratio, cut-off aware.
- Day 7: Features 2: receipt-to-onward-transfer time, counterparty diversity, cross-bank and cross-currency share, burstiness.
- Day 8: Features 3: two-hop fan-in/fan-out. Leakage tests (feature at time t unchanged if future rows are deleted).
- Day 9: XGBoost or LightGBM, imbalance handling, tune on validation only, log to MLflow.
- Day 10: Alert-budget evaluation, per-pattern breakdown, results table, model card v1.

## Next (days 11+, lean): service and MLOps, drift monitor, investigator + guardrail + eval set, ship.
