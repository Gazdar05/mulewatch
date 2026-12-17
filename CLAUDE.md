# MuleWatch: rules for Claude Code

Owner: Zayyan Gazdar (final-year CS, HELP University, Kuala Lumpur). Source of truth: MuleWatch Build Brief (15 Dec 2026). Mode: FULL build (about 34 days, range 28-40+, my estimate from the brief), including Phase 3, the GNN. Decided 2026-12-16.

University restart date: UNKNOWN. Do not assume it.

## What this is
Graph-based money-mule detector on the IBM AMLworld HI-Small synthetic benchmark. Pipeline, not a notebook: DuckDB -> features -> XGBoost/LightGBM baseline -> GNN (PyTorch Geometric) -> MLflow -> FastAPI in Docker -> drift monitor -> guard-railed LangGraph investigator (local Ollama) -> GitHub Pages demo.

## Hard rules (never break)
1. Temporal split only: train earliest, validation next, test latest. Never shuffle across time. Features for any row may use only data timestamped at or before that row's cut-off.
2. Synthetic data only. No real customer data. No client material (client names, people, or any real client document) in code, commits, docs, README or demo.
3. Never commit raw data (data/ is gitignored). Data licence is CDLA-Sharing-1.0; read before redistributing anything derived.
4. Never claim real-bank accuracy or "production-ready". Say "evaluated on a public synthetic benchmark".
5. Never state a number that is not traced to a cited source or a measured result in this repo. Label estimates. No target numbers in public docs before they are measured.
6. Do not claim to beat published results unless split, label rule and metric are identical.
7. Accuracy is meaningless at ~0.10% positives. Report PR-AUC, minority-class F1, and precision/recall at a fixed alert budget (e.g. top 100 accounts/day), plus per-pattern breakdown.
8. Re-count rows after download; the paper's table is slightly inconsistent (3.6K vs 1 in 981). Confirm column names from the actual files; do not assume.
9. Stop and ask Zayyan before: downloading data, any paid service, any step that touches student-pass or client questions, and the Phase 3 packages (PyTorch, PyTorch Geometric, WSL2). Basic free packages that the current day needs may be installed without asking (Zayyan, 2026-12-16): tell Zayyan the name, version and licence afterwards, and add them to pyproject.toml.
10. Zayyan reviews every change. Small commits, one concern each, tests with each module.
11. Never choose a scope, mode, or plan on Zayyan's behalf. If the brief offers options, ask Zayyan.
12. The GNN is never silently dropped or shrunk. If it does not fit the hardware, report the numbers and ask.
13. The tree baseline and the GNN must use the same saved split (row IDs per split), the same label rule and the same test window, so the comparison is fair.
14. Preprocessing that learns from data is fitted on TRAIN only, after the split. See docs/preprocessing_plan.md.

## Plugins and skills: these rules win
If any plugin or skill (for example Superpowers) conflicts with this file, THIS FILE wins. In particular a plugin must never override or relax:
- Explain every step in plain language BEFORE writing code (Zayyan is learning).
- Never choose a scope, mode or plan for Zayyan (rule 11): ask.
- The leakage and temporal-split rules (rules 1, 13, 14), the saved split, and the locked test: never load test or stress rows for modelling, tuning, thresholds or scoring before Day 18, and never pass an unlock reason without Zayyan. Counting rows or labels per part (to choose or document the split) is allowed.
- Never push without Zayyan's explicit approval for that push. Never use plain `--force`; a force push needs Zayyan's separate, explicit approval each time.
- Ask before installing anything beyond basic free packages (rule 9), and always before PyTorch, PyTorch Geometric, WSL2, downloads or paid services.
A plugin or skill must not auto-commit, auto-push, rewrite history, or change these rules, the split or the labels on its own. Small commits, one concern each, Zayyan reviews every change (rule 10).

## Stack
Installed: Python 3.12 venv (project requires >=3.11), DuckDB, pandas, numpy (direct dependency since Day 5), pytest; kaggle and six as dev-only extras (download); ipykernel, matplotlib and nbclient as notebook extras (Day 2). nbformat arrives as a dependency of those. lightgbm 4.7.0 (Day 9, approved by Zayyan), which brings scipy 1.18.1.

Planned, not installed: scikit-learn (not needed so far), MLflow (Phase 4, moved from Day 9 on 2026-12-17), FastAPI, Docker, GitHub Actions, Evidently or custom PSI/KS, LangGraph + Ollama (7B Q4).

Planned for Phase 3, not installed (needs Zayyan's approval at the start of Phase 3): PyTorch 2.7+ (CUDA 12.8 / cu128 wheels for the RTX 5060), PyTorch Geometric, WSL2 (PyG is easiest there).

Licences, read from the installed package metadata on 2026-12-16 (the licence texts themselves are not yet read): duckdb MIT, pandas BSD-3-Clause, pytest MIT, kaggle Apache-2.0, six MIT, ipykernel BSD-3-Clause, nbclient BSD-3-Clause, nbformat BSD-3-Clause, matplotlib (Python Software Foundation-style licence), numpy (BSD-3-Clause plus 0BSD, MIT, Zlib and CC0-1.0 parts). Read 2026-12-17: lightgbm MIT (License-Expression), scipy BSD-3-Clause-style text that also lists bundled parts such as OpenBLAS. PyTorch Geometric's own licence and all other licences are still unverified: check each before shipping.

## Hardware
i7-13650HX, 16 GB RAM, RTX 5060 8 GB. Dev under WSL2 (not set up yet; Day 1 used a native Windows venv). Ollama and GNN training cannot share the 8 GB GPU at the same time. Budget RM0.

## Open item (from the brief)
Whether a full-batch or sampled GNN trains within 8 GB VRAM on about 5M edges is UNVERIFIED. Plan for neighbour sampling and mixed precision, and measure memory at the start of Phase 3. If it does not fit, report the numbers and ask Zayyan what to do. Never silently drop the GNN.

## Phases (full plan; day ranges are planning estimates, not measurements)
0 Setup (day 1) | 1 Understand data (2-5) | 2 Baseline (6-10) | 3 GNN (11-18) | 4 Service and MLOps (19-23) | 5 Investigator, guardrail, evaluation set (24-29) | 6 Ship (30-34). See docs/TASKS.md.

## Definition of done per phase
Phase 0: row counts match paper; Phase 1: written leakage checklist + saved split; Phase 2: reproducible results table; later phases per brief section 8.

## Decisions log
- 2026-12-16: Full plan chosen by Zayyan, not lean. Earlier lean default was an assumption, now reversed.
- 2026-12-16: Database: DuckDB kept; all DB access in src/mulewatch/db.py with SQL in src/mulewatch/sql/ so a later switch stays contained.
- 2026-12-16: Day 3 labels decided by Zayyan (docs/label_definition.md): unit = account-day (main) plus transaction (secondary); account key = (bank, account id); account positive on day D if it sent or received a laundering transaction on day D ("detect today"; only accounts active on D); the 9 duplicates are kept; unlisted rows and hubs stay labelled and are tagged for reporting only; saved as Parquet in data/labels/ (not committed). Next-day forecast and a sticky "ever" label were considered and not chosen.
- 2026-12-16: Day 4 split decided by Zayyan from counts only (docs/split_definition.md): train Sep 1-6, validation Sep 7-8, test Sep 9-10 (whole days, midnight cuts); Sep 11-18 is a separate "stress" part, never in the main score, reported only as the share of its 922 positives found; attempts crossing a cut are accepted and reported as "continuing" vs "other"; one tuning block (learn on train, check on validation); GNN uses a daily growing graph (edges up to the end of the scored day, training graph = Sep 1-6); test opened once on Day 18 (Day 10 shows validation only), enforced by splits.load_split and docs/test_unlock_log.md; saved as Parquet in data/splits/ with a checksum in docs/split_manifest.json; the F1 alert threshold is chosen on VALIDATION (was TRAIN in the earlier plan).
- 2026-12-18: Day 10 approved by Zayyan as 1a, 2a, 3b, 4b, 5, 6a, 7a, 8, 9, 10 plus 11-16 (docs/model_definition.md, "Day 10 checks"; docs/model_card.md): reporting and TRAIN-only checks only, no retraining for a score. Breakdowns live in src/mulewatch/report.py (pattern type, payment format, budget curve; tags for reporting only) so the GNN uses the same code. Budgets rank by raw score. Every validation read is listed in docs/validation_use_log.md. Frozen: model models/tree_day9.txt (sha256 389df7b1...), its 40 columns, F1 cut-off 0.9801. Open for Zayyan: numerical fragility (exploding scores without regularisation) and how keep/drop decisions are made.
- 2026-12-17: Day 9 tree model approved by Zayyan as 1a, 1c, 2a, 2b-i, 2c, 2d-H2, 3a (min leaf {50, 200}), 4, 5 A-F, 6, 7, 8 M2, 9 skipped (docs/model_definition.md): LightGBM, inputs only features.FEATURES, learned from Sep 3-6 WITHOUT the hubs (they are scored and reported), class weight = negatives/positives of the fitting rows, min leaf >= 50 (an account has at most 4 rows), seed 0 and deterministic mode. Fixed order: TRAIN holdout (fit Sep 3-5, check Sep 6) -> rule H -> frozen docs/model_plan.json -> 4 validation tries (tuning_log.csv) -> rule P (simplest try inside the best try's 95% range) -> final model fitted twice (identical checksums), F1 cut-off on validation, frozen. Every result also for new (never positive on Sep 3-6) vs known accounts. MLflow moved to Phase 4 (schedule change approved 2026-12-17); learning from Sep 1-2 not tested. Keep/drop decisions still need TRAIN evidence, and the Day 9 TRAIN holdout disagreed with validation, so none was made.
- 2026-12-17: Day 8 features approved by Zayyan as 2a, 3, 5a, 7, 8c (docs/feature_definition.md): `in_partners_3d`, `two_way_partners_3d`, `max_shared_middles_in`, `cycles3_3d` (3-day window D-2..D, every path step in a strictly later minute, exact counts with no sampling or cap, a triangle is counted for the account that sends first, empty on Sep 1-2, true zeros otherwise). 40 approved columns now; the 36 earlier columns keep identical fingerprints. Day 9 reports the tree with and without these four columns (8c); the GNN gets the same node columns plus the edges. Measured note: `in_partners_3d` adds little beyond today's fan-in (1.35 times guessing among accounts with equal `in_partners`).
- 2026-12-17: Day 7 features approved by Zayyan as 1D, 2B, 3A, 4B, 5A, 6B (docs/feature_definition.md): `best_match_today`, `best_match_3d`, `match_gap_minutes` (best single receipt-send pair, smaller over larger dollars, strictly later minute, sends from day D only, receipts D-2 to D, equal matches take the shortest gap), `max_in_60min`, `median_gap_minutes` (partner transfers only, one day), `bank_size_bin` (4 bins counted on Sep 1-2: a counting window, not training rows; a bank not seen there is empty, never 0). 36 approved columns now; the 30 Day 6 columns must keep identical fingerprints. Hour of day is left out (time zone unverified), exact bank sizes are never used (215 banks have a unique size). Learned values (rates, bank sizes) are saved and applied unchanged.
- 2026-12-16: Day 5 metrics decided by Zayyan (docs/metrics_definition.md): headline = PR-AUC pooled over both validation days, each day also shown, always with minority F1 (cut-off chosen on validation, then frozen) and precision/recall/ceiling at 100 alerts a day (also 50 and 200); tied scores share places, never broken by node_id; always reported with and without the 15 hubs, listed/unlisted and continuing/other; 95% range = 200 bootstrap draws over accounts; stress = share of positives flagged at the frozen cut-off only. Floor rules: random, transfers, counterparties, ACH share, ACH count; hubs-first is a diagnostic only. Bar for models (Zayyan, 2026-12-16): at least PR-AUC 0.0270 with hubs and 0.0255 without, as a minimum not a goal; "beat" means clearly, outside the rules' 95% ranges, and reported with the share of the ceiling. Results are kept in docs/results/results.csv, which stays the official record after MLflow arrives.
- 2026-12-17: Day 6 features decided by Zayyan (docs/feature_definition.md): amounts in US dollars with 14 rates learned from TRAIN; features from today and from the 2 days before, kept separate; Sep 1-2 are not learned from by either model (their transfers still serve as history, the split is unchanged); 30 approved columns in features.FEATURES are the only allowed inputs; empty stays empty; test and stress features are built only on Day 18 under the logged unlock; saved per part in data/features/ with rates and checksums in docs/feature_manifest.json; any single feature above PR-AUC 0.10 on TRAIN must be investigated. Logs and scaling are for the GNN only (Day 12).
- 2026-12-16: Preprocessing is planned explicitly in two kinds (docs/preprocessing_plan.md). Steps that learn nothing may run before the split; steps that learn from data are fitted on TRAIN only, after Day 4. SMOTE is not used by default. Day 3 is labels, account key and duplicates, not model preprocessing.
