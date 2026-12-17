# MuleWatch task list: FULL plan (includes the GNN), days 1 to 34
Decided by Zayyan on 2026-12-16. All day counts and ranges are planning estimates from the brief (about 34 days, range 28-40+), not measurements. Downloads, paid services and the Phase 3 packages (PyTorch, PyTorch Geometric, WSL2) always need Zayyan's approval first; basic free packages may be installed and reported afterwards (CLAUDE.md rule 9). Exit tests are from section 8 of the brief.

Design rule from day 1: the label rule (day 3) and the split (day 4) are saved as files of row IDs / account IDs that BOTH the tree model and the GNN load, so the Phase 3 comparison uses the same split, labels and test window.

## Phase 0: Setup
Exit test: row counts match the paper's table (done, except the paper's inconsistent 3.6K); GPU visible to PyTorch (moved to day 11, when PyTorch is installed).
- Day 1 (DONE 2026-12-15): venv, dependencies, HI-Small downloaded, loaded into DuckDB, columns/types/duplicates/timestamps validated, row counts compared with the paper. See docs/day1_validation.md. Still open from the original day 1 text: WSL2 (needed only from Phase 3, to be approved then).

## Phase 1: Understand the data
Exit test: written leakage checklist; split saved. Preprocessing plan: docs/preprocessing_plan.md.
- Day 2 (DONE 2026-12-16): Schema, data dictionary, distributions (amounts, currencies, formats, banks, transactions per account, rows per day), data card draft. Main output: notebooks/02_eda_hi_small.ipynb.
- Day 3 (DONE 2026-12-16): Labels, account key, duplicates. Decided by Zayyan: account-day detection label (positive if the account sent or received laundering that day), account key (bank, account id), duplicates kept, unlisted and hub tagged for reporting. Saved as Parquet by scripts/build_labels.py. See docs/label_definition.md. Day 3 is NOT model preprocessing: most preprocessing happens on days 6 to 9, after the day 4 split, and anything that learns from data is fitted on TRAIN only.
- Day 4 (DONE 2026-12-16): Temporal split decided by Zayyan from counts only: train Sep 1-6, validation Sep 7-8, test Sep 9-10, Sep 11-18 as a separate stress part. Saved as Parquet by scripts/build_splits.py with a checksum manifest; the test is locked and every unlock is logged. See docs/split_definition.md and the preprocessing schedule in docs/preprocessing_plan.md. Still to do in later days: report every result with and without the 15 hubs, per test day, and "continuing" vs "other" positives.
- Day 5 (DONE 2026-12-16): Metrics (PR-AUC, minority F1, precision/recall/ceiling at 100 alerts a day, 95% ranges) and simple rules, scored on validation only. Best PR-AUC 0.0270 with the hubs (counterparties today) and 0.0255 without (ACH count); random is 0.0036. Saved by scripts/run_baselines.py in docs/results/results.csv. See docs/metrics_definition.md. The pattern-type and payment-format breakdowns wait for Day 10.

## Phase 2: Baseline
Exit test: reproducible results table. Preprocessing that learns from data happens here, on TRAIN only (see docs/preprocessing_plan.md).
- Day 6 (DONE 2026-12-17): 30 features from today and the 2 days before: activity, payment types, US dollars (TRAIN rates), history, new partners. Built for train and validation by scripts/build_features.py; test and stress wait for Day 18. Sep 1-2 are not learned from. No feature passed the 0.10 "too good to be true" alarm. See docs/feature_definition.md.
- Day 7 (DONE 2026-12-17): 6 more features, 36 in total: best matched amount same day and over 3 days with its gap in minutes, busiest 60 minutes, median gap between transfers, bank size in 4 bins counted on Sep 1-2. Approved by Zayyan as 1D, 2B, 3A, 4B, 5A, 6B. The 30 Day 6 columns are unchanged (byte-identical). Not built, by decision: hour of day (the time zone is unverified). Not built, not in the approved set: cross-bank and cross-currency shares (no laundering transfer in TRAIN changes currency: probably a simulator habit). See docs/feature_definition.md.
- Day 8 (DONE 2026-12-17): 4 more features, 40 in total: fan-in over 3 days, two-way partners, shared middles (scatter-gather) and 3-step cycles. Approved by Zayyan as 2a, 3, 5a, 7, 8c. The 36 earlier columns are unchanged (byte-identical). Not built, by decision: repeated partners, fan-out by direction, two-step reach, how busy the partners are (a hub back door). Day 9 reports the tree with and without these four columns (option 8c). See docs/feature_definition.md.
- Day 9 (DONE 2026-12-17): LightGBM 4.7.0 on the 40 columns, learned from Sep 3-6 without the hubs, class weight from the fitting rows (264.65), minimum leaf of at least 50 rows against memorisation. Approved by Zayyan as 1a, 1c, 2a, 2b-i, 2c, 2d-H2, 3a, 4, 5 A-F, 6, 7, 8 (M2), 9 skipped. Order: TRAIN holdout (Sep 3-5 to Sep 6), then a frozen plan, then 4 validation tries, logged in docs/results/tuning_log.csv. Picked leaves 15, min leaf 200: validation PR-AUC 0.393 (95% range 0.369-0.415), 0.312 on accounts never positive in training; 0 of 651 unlisted positives found. Ablations reported; no keep or drop decision, because the TRAIN holdout ranks them differently from validation. See docs/model_definition.md. **Schedule change approved by Zayyan on 2026-12-17: MLflow moves from Day 9 to Phase 4** (next to the model registry); Day 9 logs every try to a CSV, which is imported into MLflow then.
- Day 10 (DONE 2026-12-18): Alert-budget evaluation (50 to 5,000 a day, raw-score ranking), per-pattern and per-payment-format breakdowns, what the tree relies on (gain and TreeSHAP contributions), TRAIN-only checks (shuffled labels: no leak signal; exact lookup: guessing; depth-3 tree; calendar; novelty), ablation without ACH, results summary (docs/results/summary.md), model card v1 (docs/model_card.md), validation use log. Approved by Zayyan as 1a, 2a, 3b, 4b, 5, 6a, 7a, 8, 9, 10 plus 11-16. Main findings: the tree catches ACH laundering in listed patterns and none of the unlisted or non-ACH laundering at 100 a day; the learning setup is numerically fragile (exploding scores in some fits), which explains the holdout disagreement better than the weekend guess. Nothing was retrained; the model, its 40 columns and the F1 cut-off 0.9801 stay frozen. Validation only: the test rows stay locked until Day 18.

## Phase 3: GNN (days 11-18)
Exit test: fair comparison against the baseline on the same test window.
Start of phase needs approval for: PyTorch, PyTorch Geometric, WSL2. Approved by Zayyan on 2026-12-18 (Day 11): native Windows, no WSL2 (pyg_lib has Windows wheels); torch 2.14.1+cu130, torch_geometric 2.8.1, pyg_lib 0.10.0. Licences in CLAUDE.md.
- Day 11 (DONE 2026-12-18): approved as 0, 1c, 2a, 3a, 4a, 5a, 6b. Native Windows; torch 2.14.1+cu130, torch_geometric 2.8.1, pyg_lib 0.10.0 installed after Zayyan's yes; GPU check PASS (docs/gpu_check.md); GPU guard; memory measured for 48 settings on random graphs of the real size (docs/gnn_memory.md): width 64, 2 layers, mixed precision, both ways fits (4.8 GB full batch, 0.7 GB sampled); the GNN is not dropped or shrunk. tree v2 / GNN budget of 8 tries each fixed in docs/model_plan_v2.json. Original text: Install (after approval), GPU check. Measure memory first: can full-batch or sampled training fit 8 GB VRAM on about 5M edges? UNVERIFIED. If not, report the numbers and ask Zayyan; never silently drop or shrink the GNN.
- Day 12: Build the PyG data object on the transaction graph from the saved split; edge timestamps kept; features from the same cut-off-aware pipeline.
- Day 13: Neighbour sampling that only uses edges at or before each cut-off; leakage tests for sampling and message passing.
- Day 14-15: GIN or Multi-GNN style layers (edge features, directed message passing); mixed precision; first training runs on validation only.
- Day 16: Ablations (e.g. layers, sampling size, with/without edge features, with/without baseline features).
- Day 17: 8 GB memory and time profiling, written up with measured numbers.
- Day 17b (added by Zayyan on 2026-12-18, schedule change, Day 11 option 6b-ii): tree v2, a regularised LightGBM with the same 8-try validation budget as the GNN (docs/model_plan_v2.json). Order as Day 9: TRAIN holdout, frozen tries, 8 validation tries, rule P, final model with its own manifest. Tree v1 stays frozen. Both trees are reported on Day 18.
- Day 18: Fair comparison against the baseline on the SAME test window, SAME labels and SAME metrics (PR-AUC, minority F1, precision/recall at alert budget K, per-pattern). Test window touched once, for both models together (unlock logged in docs/test_unlock_log.md). Model card v2.

## Phase 4: Service and MLOps (days 19-23)
Exit test: CI green; container starts and scores.
- FastAPI scoring API in Docker: score an account, return risk, top reasons and the evidence subgraph. Unit and API tests in GitHub Actions.
- MLflow tracking and model registry (moved here from Day 9 by Zayyan on 2026-12-17): import docs/results/tuning_log.csv, holdout.csv and ablations.csv as MLflow runs first; docs/results/results.csv stays the official record. Export the tree model to ONNX for the browser demo.
- Drift monitor (Evidently or custom PSI/KS) comparing recent features with the training window, on a schedule.

## Phase 5: Investigator, guardrail, evaluation set (days 24-29)
Exit test: published pass rate and failure cases.
- LangGraph agent on local Ollama (7B Q4) with tools: account summary, neighbours, pattern lookup, read-only SQL on DuckDB.
- Figure guardrail: every number in an answer is checked against tool outputs; unsupported sentences are blocked or rewritten.
- 30-50 questions with expected facts, scored automatically, plus error analysis. Ollama and GNN training never share the GPU.

## Phase 6: Ship (days 30-34)
Exit test: a stranger can understand and run it in 10 minutes.
- GitHub Pages demo: precomputed alerts, subgraph pictures, in-browser scorer (ONNX Runtime Web).
- README with measured results and limits, model card, data card, licence check of every dependency, CDLA-Sharing-1.0 review of anything derived.
- Three-minute demo video (the guardrail refusing an unsupported figure), LinkedIn post, resume bullets. Wording: "evaluated on a public synthetic benchmark".
