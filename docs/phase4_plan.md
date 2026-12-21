# Plan for Phases 4 to 6: service, investigator, demo (PLAN ONLY)

**Status: a plan, not started. Nothing has been installed for it.** Written 2026-12-21 overnight, from docs/TASKS.md and the brief's phase list in CLAUDE.md. Day counts are planning estimates, not measurements. Every choice marked **[Zayyan decides]** is open; CLAUDE.md rule 11 says I don't choose scope for you. Every step marked **[approval: install]**, **[approval: download]** or **[approval: push]** waits for your explicit yes.

Starting point: Day 18 (the one opening of the test days) is not done yet. Some steps below depend on it and are marked **[after Day 18]**.

## Ground rules carried into these phases

- The service, the drift monitor and the demo reuse the frozen models and their saved TRAIN-learned values (USD rates, bank-size bins, GNN scaling) unchanged. Nothing is refitted to serve.
- Test and stress rows appear in no service, demo or evaluation-set file before the Day 18 opening, and after it only as already-scored results.
- `docs/results/results.csv` stays the official record after MLflow arrives (Day 5 decision).
- "Evaluated on a public synthetic benchmark" in every public text; no "production-ready".
- Ollama and GNN training never share the GPU (the GPU guard refuses `ollama` by name).

## Phase 4: service and MLOps (estimate: days 19-23)

Exit test (TASKS.md): CI green; the container starts and scores.

| Step | What | Needs |
|---|---|---|
| 4.1 | **Which model the API serves.** Options: (a) the headline tree only (small, CPU, simple), (b) the GNN (needs PyTorch in the image and the 3-day graph at request time), (c) both, tree by default. | **[Zayyan decides] [after Day 18]** |
| 4.2 | FastAPI app: score one account-day, return the score, the top reasons (tree contributions, as on Day 10) and the evidence subgraph (the account's transfers in the 3-day window). Unit and API tests with planted bugs, like every module. | **[approval: install]** fastapi, uvicorn, httpx (for tests); licences read before install |
| 4.3 | Docker image. Docker Desktop on Windows, or Docker inside WSL2 (not set up). If the GNN is served, a CPU-only PyTorch build avoids shipping the NVIDIA CUDA libraries, whose licence must be read first (CLAUDE.md). | **[approval: install]** Docker; **[Zayyan decides]** Desktop or WSL2; licence check |
| 4.4 | GitHub Actions: CI already runs the tests without torch (`.github/workflows/ci.yml`). Add the API tests and a container build-and-score smoke test. | Changes reach GitHub only with **[approval: push]** |
| 4.5 | MLflow tracking and registry: import `tuning_log.csv`, `holdout.csv`, `ablations.csv`, the GNN and tree v2 run logs as runs first; register the three frozen models with their sha256. Local file store, no server. | **[approval: install]** mlflow |
| 4.6 | ONNX export of the tree for the browser demo; check that ONNX scores equal LightGBM scores on validation (a reproducibility read, logged). | **[approval: install]** an ONNX converter and onnxruntime; **[Zayyan decides]** which converter |
| 4.7 | Drift monitor: compare recent feature distributions with the TRAIN learning rows. Options: (a) custom PSI and KS in numpy/scipy (no install), (b) Evidently. Run on a schedule (a script plus Windows Task Scheduler, or a CI job). Which days count as "recent" in a synthetic dataset is itself a decision: stress days only after Day 18. | **[Zayyan decides]** (a) or (b); (b) needs **[approval: install]** |

## Phase 5: investigator, guardrail, evaluation set (estimate: days 24-29)

Exit test: a published pass rate and failure cases.

| Step | What | Needs |
|---|---|---|
| 5.1 | Local LLM through Ollama, a 7B model at 4-bit (the brief). Which model, and its licence, are open. About 4-5 GB of download (estimate, not measured). | **[approval: install]** Ollama; **[approval: download]** the model; **[Zayyan decides]** the model |
| 5.2 | LangGraph agent with read-only tools: account summary, neighbours, pattern lookup, read-only SQL on DuckDB (a read-only connection plus an allow-list of tables; the split's locked parts not reachable before Day 18). | **[approval: install]** langgraph and its dependencies |
| 5.3 | Figure guardrail: every number in an answer must match a number in the tool outputs of that conversation; an unsupported sentence is blocked or rewritten. Tested with planted wrong figures. | none beyond 5.2 |
| 5.4 | Evaluation set: 30-50 questions with the expected facts, scored automatically; error analysis of every failure; the pass rate published with the failures. Written before the agent is tuned, like the frozen tries files. | **[Zayyan decides]** the number of questions and who writes them |
| 5.5 | GPU sharing: the investigator runs only when no training runs (GPU guard), or on CPU. | **[Zayyan decides]** GPU or CPU for the LLM |

## Phase 6: ship (estimate: days 30-34)

Exit test: a stranger can understand and run it in 10 minutes.

| Step | What | Needs |
|---|---|---|
| 6.1 | GitHub Pages demo: precomputed alerts, subgraph pictures, the in-browser tree scorer (ONNX Runtime Web). The explainer page (docs/explainer/) is local today and not linked from the README; whether it becomes part of the demo is open. | **[Zayyan decides]**; publishing needs **[approval: push]** |
| 6.2 | *(Read on 2026-12-21, see docs/data_card.md: demo files show results only, labels instead of real ids, no raw rows.)* **CDLA-Sharing-1.0 review** of anything derived from the data that is shown or shipped (precomputed alerts, pictures, demo files). Not read tonight, as instructed: an open item for you. | **[Zayyan]** reads it or asks |
| 6.3 | Licence check of every dependency actually shipped (CLAUDE.md lists the ones read so far and the ones still unverified). | none |
| 6.4 | README with measured results and limits, model cards (v1, v2), data card. Numbers only from docs/results and the test results after Day 18. | **[after Day 18]** |
| 6.5 | Three-minute demo video, LinkedIn post, resume bullets (docs/resume_facts.md is the source). | **[Zayyan decides]** |

## Order and dependencies

Day 18 opening, then 4.1 (which model to serve), then 4.2-4.4, with 4.5-4.7 alongside. Phase 5 needs only the DuckDB tables and the frozen models, so it can start before Phase 4 ends if you want. Phase 6 needs Day 18 and the CDLA review.
