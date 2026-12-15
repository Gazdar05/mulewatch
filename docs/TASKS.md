# MuleWatch task list: FULL plan (includes the GNN), days 1 to 34
Decided by Zayyan on 2026-12-16. All day counts and ranges are planning estimates from the brief (about 34 days, range 28-40+), not measurements. Installs, downloads and paid services always need Zayyan's approval first. Phase exit tests below are summarised from the brief's per-phase definitions; check against the brief before closing a phase.

Design rule from day 1: the label rule (day 3) and the split (day 4) are saved as files of row IDs / account IDs that BOTH the tree model and the GNN load, so the Phase 3 comparison uses the same split, labels and test window.

## Phase 0: Setup
- Day 1 (DONE 2026-12-15): venv, dependencies, HI-Small downloaded, loaded into DuckDB, columns/types/duplicates/timestamps validated, row counts compared with the paper. See docs/day1_validation.md. Still open from the original day 1 text: WSL2 (needed only from Phase 3, to be approved then).

## Phase 1: Understand the data
- Day 2: Schema, data dictionary, distributions (amounts, currencies, formats, banks, transactions per account, rows per day), data card draft.
- Day 3: Laundering rate re-count (done once on day 1: 5,177). Define the account label rule (e.g. positive if it sends or receives a laundering transaction in the window). Reconcile the patterns file (3,209 lines) with the 5,177 laundering rows. Save the label rule in a loadable form.
- Day 4: Temporal split (train/validation/test) chosen by row and positive counts, not equal calendar days (see day 1 finding). Saved to disk as row IDs per split, loadable by both models. Fill docs/leakage_checklist.md.
- Day 5: Majority-class and simple rule-based scores. Metric module: PR-AUC, minority F1, precision/recall at alert budget K. Unit tests for metrics.

## Phase 2: Baseline
- Day 6: Features 1: in/out degree, counts and amounts in/out, in/out ratio, cut-off aware.
- Day 7: Features 2: receipt-to-onward-transfer time, counterparty diversity, cross-bank and cross-currency share, burstiness.
- Day 8: Features 3: two-hop fan-in/fan-out. Leakage tests (feature at time t unchanged if future rows are deleted).
- Day 9: XGBoost or LightGBM, imbalance handling, tune on validation only, log to MLflow.
- Day 10: Alert-budget evaluation, per-pattern breakdown, results table, model card v1.

## Phase 3: GNN (days 11-18)
Start of phase needs approval for: PyTorch 2.7+ (cu128 wheels for the RTX 5060), PyTorch Geometric, WSL2. Licences of these are unverified until checked.
- Day 11: Install (after approval), GPU check. Measure memory first: can full-batch or sampled training fit 8 GB VRAM on about 5M edges? UNVERIFIED. If not, report the numbers and ask Zayyan; never silently drop or shrink the GNN.
- Day 12: Build the PyG data object on the transaction graph from the saved split; edge timestamps kept; features from the same cut-off-aware pipeline.
- Day 13: Neighbour sampling that only uses edges at or before each cut-off; leakage tests for sampling and message passing.
- Day 14-15: GIN or Multi-GNN style layers (edge features, directed message passing); mixed precision; first training runs on validation only.
- Day 16: Ablations (e.g. layers, sampling size, with/without edge features, with/without baseline features).
- Day 17: 8 GB memory and time profiling, written up with measured numbers.
- Day 18: Fair comparison against the baseline on the SAME test window, SAME labels and SAME metrics (PR-AUC, minority F1, precision/recall at alert budget K, per-pattern). Test window touched once. Model card v2.

## Phase 4: Service and MLOps (days 19-23)
FastAPI scoring service in Docker, MLflow model registry/versioning, drift monitor (Evidently or custom PSI/KS), GitHub Actions CI, tests. GPU is free at this point (no Ollama running during training).

## Phase 5: Investigator, guardrail, evaluation set (days 24-29)
LangGraph investigator on local Ollama (7B Q4), guardrail layer, 30-50 question evaluation set with written pass criteria. Ollama and GNN training never run on the GPU at the same time.

## Phase 6: Ship (days 30-34)
GitHub Pages demo, README with measured results only, limits section, model card, licence check of every dependency, CDLA-Sharing-1.0 review of anything derived from the data. Wording: "evaluated on a public synthetic benchmark".
