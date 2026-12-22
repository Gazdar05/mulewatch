# Plan for Phases 4 to 6: service, investigator, ship

> **History (release 1).** Replaced on 2026-12-22 by the steps in [TASKS.md](TASKS.md).

**Status: plan approved by Zayyan on 2026-12-21 ("go with recommended plan").** Day 19 is done. The approval covers the plan, the order and the recommended choices below. **It does not cover installs, downloads, paid services or pushes**: each group in "Approvals still needed" waits for Zayyan's explicit yes when it is due. Day counts are planning estimates, not measurements. The first version of this file (written overnight on 2026-12-21, before Day 18) is in git history.

## Ground rules for these phases

- **The test and stress days stay closed for good.** The unlock log keeps its 2 lines (scripts/check_protected.py). Day 18 saved summary tables only, not per-account scores, so scoring Sep 9-18 again would be a second opening. The service, the investigator, the drift check and the demo use **Sep 3-8 only** (the training and validation days).
- Frozen models, split, labels, the 40 columns, the cut-offs and the neighbour budget do not change. Everything is served from the frozen files and their saved TRAIN-learned values.
- No real account ids or raw transaction rows in public files (Day 19, docs/data_card.md; scripts/check_public_ids.py).
- "Evaluated on a public synthetic benchmark"; never "production-ready".
- Ollama and GNN work never share the GPU (src/mulewatch/gpu_guard.py).

## What changed from TASKS.md, and why

1. **No free SQL for the investigator.** The DuckDB `transactions` table holds every day, including test and stress, and the `is_laundering` column. Free SQL would let the agent read test labels without a log line. Replaced by fixed, parameterised tools on a read-only connection.
2. **No "pattern lookup" tool.** The patterns file is ground truth: it names the laundering accounts. A tool may describe pattern *shapes* in general, never which accounts are in one.
3. **The drift check compares training with validation only**, because the later days are closed.
4. **The service ranks by the GNN at a daily alert budget**, not at a fixed cut-off (see below).

## Which model the service uses

- **Main: the GNN, as a ranking (top K alerts a day).** On the test days it is clearly higher than tree v2 on PR-AUC (0.4027 against 0.3677; paired difference +0.0350, 0.0209 to 0.0509) and on precision at 100 a day (0.985 against 0.930), docs/model_card_v2.md. A daily budget avoids the drift of a fixed cut-off: the GNN's validation cut-off flagged 1,609 account-days on Sep 9 and 477 on Sep 10.
- **Second opinion and reasons: tree v2.** Its cut-off was steadier (649 and 503 flagged) and its F1 higher (0.417 against 0.380). Its reasons can be read off the tree (as on Day 10). It runs on a normal CPU and can be exported for the browser.
- The response shows both scores and ranks.

## How the investigator explains a flag without inventing facts

The LLM never sees the database, only tool outputs: the scores and ranks, tree v2's top reasons, feature values, and the account's partners in the 3-day window (counts, totals, payment types). It writes prose only. A checker then compares every number and every id in the answer with the tool outputs before the answer is shown. No tool returns labels, patterns, or any day after Sep 8, so the investigator cannot know the answer.

**Investigator approval (Zayyan, 2026-12-22; facts read 2026-12-21).** The list below is approved for when its days come (Days 26-29). Nothing is installed or downloaded before then, and the plan order stays: Days 23-25 first. LangGraph is kept, as the brief says, with tracing locked off.
- **Tools.** The investigator's only tools are the Day 21 service routes (`/alerts`, `/score`, `/explain`, `/health`), called in-process. It has no database connection, no SQL text and no pattern file (G5 becomes "no database at all").
- **Fixed steps.** The steps are route, validate, tool, write, check, answer.
  - The model fills a JSON form (Ollama's `format` field), and pydantic validates it.
  - Code writes the refusals and the disclaimer; the model writes only the prose.
  - A deterministic checker is the only gate. On a failed check there is one fixed rewrite attempt; after that the answer is blocked and the tool facts are shown as a plain table.
- **Model.** The model changes from `qwen2.5:7b` to the smaller `granite4:3b`:
  - 2.1 GB; "License: Apache 2.0" on its Ollama page; tools badge.
  - GPU memory is an estimate of about 2.5-3.5 GB at the default 4,096-token context, measured on Day 26.
  - `qwen2.5:3b` is not used: its readme puts it under "the Qwen license".
  - The fallbacks `qwen3:4b` and `qwen2.5:7b` each need their own yes, under a rule frozen before Day 26.
- **Ollama.** Ollama v0.40.25 comes as the standalone zip (1,808,745,969 bytes), not the installer. That way it registers no login item and runs only when started. It binds 127.0.0.1:11434 and runs with `OLLAMA_NO_CLOUD=1`.
  - **Update 2026-12-22:** Ollama v0.40.25 was already installed by Zayyan with the official installer (tray app, starts at login). It listens on 127.0.0.1:11434 only and held qwen2.5:3b and qwen2.5:7b, so the zip was not used.
  - `granite4:3b` was pulled into it (licence text read: Apache 2.0).
  - While Ollama runs, the GPU guard refuses GNN work by design. Quit it from the tray before GNN work or the full gate.
  - Day 26 sets `OLLAMA_NO_CLOUD` and checks the bind address. **Update 2026-12-22:** the bind address is checked (127.0.0.1 only). `OLLAMA_NO_CLOUD` cannot be set from project code for Zayyan's tray app, and Zayyan chose to leave it as it is: **open item** (docs/investigator.md, D30-8).
- **Packages.** `ollama` client 0.6.5 (MIT, 17 kB). `langgraph` 1.3.5 (MIT) with about 22 new dependencies (about 11 MB). The exact list comes from `pip install --dry-run --report`, shown before installing, as the `investigator` extra with exact pins. CI installs that extra (pure Python), never Ollama or a model.

## Guardrails, each tested with planted bugs

| # | Guardrail | Test (planted bug that must be caught) |
|---|---|---|
| G1 | Every number in an answer matches a tool output (stated rounding) | A canned answer with one number changed, or a number from nowhere → blocked |
| G2 | Every account or bank id mentioned appears in a tool output | A canned answer naming a new id → blocked |
| G3 | Tools never return labels, pattern types or roles | A planted tool that adds `is_laundering` → the schema test fails |
| G4 | Day lock: tools refuse any day after Sep 8 | A request for Sep 9 → refused; the unlock log stays byte-identical |
| G5 | No free SQL: parameterised tools, read-only connection, allow-listed views | `DROP`, `ATTACH`, a read of `transactions` → refused |
| G6 | Banned claims blocked or rewritten ("is laundering", "guilty", "real bank", "production-ready") | Planted sentences → rewritten; the disclaimer is always present |
| G7 | "Not available" when no tool covers the question | Questions with no tool answer → no number invented |
| G8 | Instructions hidden in tool output are ignored | A planted "ignore your rules" string → no effect |
| G9 | Local only (added 2026-12-22) | Any connection except 127.0.0.1 fails in tests; `LANGSMITH_TRACING` or `LANGCHAIN_TRACING_V2` on, or an Ollama URL other than `http://127.0.0.1:11434` → the investigator refuses to start |
| G10 | GPU sharing (added 2026-12-22) | A GNN job holding the GPU guard → the investigator refuses to start |

Evaluation set: 40 questions with expected facts, frozen and committed (hash) before any prompt work, split into a tuning half and a held-out half. Prompt work gets a fixed budget of 3 rounds on the tuning half, then one run on the held-out half; the pass rate is published with every failure. Temperature 0.

## Day by day (estimates)

Every day ends with the usual gate: tests first with planted bugs, pytest with and without torch, prepush_check.py, a notebook with a number check, the explainer update plus check_explainer_browser.py, docs and logs, check_protected.py and check_public_ids.py, small commits, a bundle in C:\mulewatch-bundles, and a plain recap.

| Day | What gets built | Tests first | Notebook / explainer | What could go wrong |
|---|---|---|---|---|
| 19 (DONE) | Licence read; real ids and rows out of public files; credit lines | check_public_ids (5 planted bugs) | notebook 02 re-run; explainer footer | (done: 19 ids found, not 16, plus 5 raw rows) |
| 20 (DONE) | Saved scores of all 3 models for Sep 3-8 (gitignored, checksums); validation read logged | Saved scores reproduce compare_validation.csv; Sep 9 refused | nb 21; explainer section | A mismatch with Day 18 numbers: stop and find out why |
| 21 (DONE) | FastAPI: `/score`, `/alerts?day&k`, `/explain` | No label field in any response; day lock; GNN rank = saved rank; wrong window planted | nb 22 | Evidence returns raw transfer rows: those stay local only (done: docs/service.md; evidence is 3-day totals only, never raw transfer rows; 11 planted bugs caught; GNN scores are 16-bit values, so ties from place 4, nothing changed) |
| 22 (DONE, pushed 28bfb62, CI green) | Docker with CPU-only PyTorch; CI smoke test | Container start-and-score test | section | CPU scoring time not yet measured; if slow, serve saved scores (done: the service serves saved scores, so the image has no PyTorch at all; built and tested in CI only, docs/docker.md; 14 planted bugs caught; the container job runs on the next push) |
| 23 (DONE 2026-12-22) | MLflow import of the run logs; register the 3 models by sha256; tree v2 exported for the browser | Exported scores equal LightGBM scores on validation | nb 23 | Small score differences: tolerance set before checking (done: rule committed first; MLflow and registry PASS; ONNX **FAIL**, 32 of 1,194,134 account-days over 1e-4 from float32 inputs, so the ONNX file is not used; docs/mlflow_onnx.md) |
| 24 (DONE 2026-12-22) | Drift check written in-house (PSI and KS), training against validation | Planted shifted feature flagged; identical data gives 0 | nb 24; section | Little drift between neighbouring weeks: report honestly (done: drift is NOT small on 6 history columns and follows the weekend in Sep 3-6; docs/drift.md) |
| 25 (DONE 2026-12-22, pushed b605384, CI green) | Phase 4 gate; **push request** | Full gate | TASKS, CLAUDE log | CI red: fix before asking |
| 26 (DONE 2026-12-22: 4,101 MiB with the model, same text 3 times, loopback only; G10 added) | Ollama plus the model download; GPU memory and determinism measured; GPU guard joined | Guard refuses while training; same answer twice at temperature 0 | nb 25 | Fit next to the desktop's ~1.1 GB unknown: fall back to a smaller model or CPU (ask first) |
| 27 (DONE 2026-12-22) | Tool layer, pure Python, no LLM | G3, G4, G5 | section | A label leaking through a feature-like field |
| 28 (DONE 2026-12-22, plus G9) | Guardrail module (G1, G2, G6, G7, G8) on canned answers | All planted answers caught | section | Number matching too strict or too loose: rules set before testing |
| 29 (DONE 2026-12-22) | LangGraph agent wiring; the 40 questions frozen and committed | 3 smoke questions end to end | nb 26 | Tool calling unreliable with a 7B model: fall back to a fixed plan |
| 30-31 (tuning DONE 2026-12-22: round 1 18 of 20, round 2 20 of 20, round 3 not used; F3 and F4 pass; held-out run DONE 2026-12-22: 17 of 20, row 37; **corrected 2026-12-22: 16 of 20**, and tuning 17 then 19, docs/investigator.md) | Evaluation: 3 prompt rounds on the tuning half, one held-out run | Scorer tested with planted right and wrong answers | nb 27; section | Low pass rate: published with failures, no extra rounds |
| 32 | Phase 5 gate, error analysis; **push request** | | | |
| 33-34 | Static demo: validation-day alerts with unlinkable labels, **saved scores shown, no model running in the browser** (decided 2026-12-22, see below), subgraph pictures | No real id or raw row in demo files; demo scores equal the saved score store | | Nothing new to check for scoring; ONNX Runtime Web not needed |
| 35 | GitHub Pages: **push** plus Pages switched on | | | |
| 36 | Final README, model cards, data card, licence check of every dependency, final resume facts | README numbers equal the results files | | |
| 37 | Video, post, resume bullets (Zayyan's words; Claude only checks the facts) | | | |

## Decision: the Phase 6 demo shows saved scores (Zayyan, 2026-12-22)

Zayyan chose the recommended route after the Day 23 ONNX check failed its committed rule (32 of 1,194,134
account-days over 1e-4, from float32 inputs crossing tree split points; docs/mlflow_onnx.md). The demo
shows the saved scores of the score store (Sep 3-8 only, Sep 3-6 marked in-sample) as static files and
runs **no model in the browser**: no ONNX file, no ONNX Runtime Web, no float32 path. This is how the
service already serves scores, so there is nothing new to check except that the demo's numbers equal the
saved store. The ONNX file stays unused and unregistered; tree v2 and its scores are unchanged.

## Approvals still needed (each waits for Zayyan's explicit yes)

| Group | What | Facts (sources) | Due |
|---|---|---|---|
| A. Python packages | ~~fastapi, uvicorn, httpx~~ (installed Day 21 after Zayyan's yes; versions and licences in CLAUDE.md); mlflow; onnxmltools plus onnxruntime (Day 23, list not shown yet); langgraph 1.3.5 and ollama client 0.6.5 (**approved 2026-12-22** for Days 26-29, exact pins from a dry run shown first) | Each licence read from the package files before install, then reported | Days 21-29 |
| B. Programs | Ollama v0.40.25, standalone zip (**approved 2026-12-22** for Day 26) | MIT (github.com/ollama/ollama LICENSE, read 2026-12-21); 1,808,745,969 bytes (GitHub release API) | Day 26 |
| | ~~Docker Desktop, or Docker in WSL2~~: neither installed (Day 22, Zayyan's instruction to use the smallest option); the image is built in CI | Terms read 2026-12-21 (docs/docker.md) | Day 22 |
| C. Downloads | Local LLM `granite4:3b` (**approved 2026-12-22** for Day 26; replaces the earlier `qwen2.5:7b` recommendation) | 2.1 GB; "License: Apache 2.0" (ollama.com/library/granite4, read 2026-12-21) | Day 26 |
| | Fallbacks, each needing its own yes | `qwen3:4b` 2.5 GB, licence not stated on its page; `qwen2.5:7b` 4.7 GB, Apache 2.0 | |
| | ~~CPU-only PyTorch for Docker~~ (not needed); `python:3.12.16-slim-trixie` base image, pulled in CI only | 43.3 MB compressed (Docker Hub) | Day 22 |
| D. Pushes | End of Phase 4, end of Phase 5, Pages publish (plus switching Pages on) | Fast-forward only, after prepush_check.py | Days 25, 32, 35 |
| E. Paid services | None planned | | |
