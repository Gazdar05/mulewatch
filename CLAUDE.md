# MuleWatch: rules for Claude Code

Owner: Zayyan Gazdar (final-year CS, HELP University, Kuala Lumpur). Source of truth: MuleWatch Build Brief (15 Dec 2026). Mode: LEAN build (skip GNN, Phase 3) unless Zayyan says otherwise.

## What this is
Graph-based money-mule detector on the IBM AMLworld HI-Small synthetic benchmark. Pipeline, not a notebook: DuckDB -> features -> XGBoost/LightGBM -> MLflow -> FastAPI in Docker -> drift monitor -> guard-railed LangGraph investigator (local Ollama) -> GitHub Pages demo.

## Hard rules (never break)
1. Temporal split only: train earliest, validation next, test latest. Never shuffle across time. Features for any row may use only data timestamped at or before that row's cut-off.
2. Synthetic data only. No real customer data. No client material (client names, people, or any real client document) in code, commits, docs, README or demo.
3. Never commit raw data (data/ is gitignored). Data licence is CDLA-Sharing-1.0; read before redistributing anything derived.
4. Never claim real-bank accuracy or "production-ready". Say "evaluated on a public synthetic benchmark".
5. Never state a number that is not traced to a cited source or a measured result in this repo. Label estimates. No target numbers in public docs before they are measured.
6. Do not claim to beat published results unless split, label rule and metric are identical.
7. Accuracy is meaningless at ~0.10% positives. Report PR-AUC, minority-class F1, and precision/recall at a fixed alert budget (e.g. top 100 accounts/day), plus per-pattern breakdown.
8. Re-count rows after download; the paper's table is slightly inconsistent (3.6K vs 1 in 981). Confirm column names from the actual files; do not assume.
9. Stop and ask Zayyan before: downloading data, adding a dependency, any paid service, any step that touches student-pass or client questions.
10. Zayyan reviews every change. Small commits, one concern each, tests with each module.

## Stack
Python 3.11+, DuckDB, pandas, XGBoost or LightGBM, scikit-learn, MLflow, FastAPI, Docker, GitHub Actions, Evidently or custom PSI/KS, LangGraph + Ollama (7B Q4), pytest. Licences for these were not verified in the brief: check each before shipping.

## Hardware
i7-13650HX, 16 GB RAM, RTX 5060 8 GB. Dev under WSL2. Ollama and any GPU training cannot share the GPU at the same time. Budget RM0.

## Phases (lean)
0 Setup (day 1) | 1 Understand data (2-5) | 2 Baseline (6-10) | 4 Service and MLOps | 5 Investigator + guardrail + 30-50 question eval | 6 Ship. See docs/TASKS.md.

## Definition of done per phase
Phase 0: row counts match paper; Phase 1: written leakage checklist + saved split; Phase 2: reproducible results table; later phases per brief section 8.
