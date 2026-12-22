# MuleWatch

Finds accounts involved in laundering in IBM AMLworld, a public synthetic benchmark.
Owner: Zayyan, a final-year student who is learning. Use simple words.
Pipeline: DuckDB -> features -> tree and GNN -> local service -> investigator -> static demo.

A positive label means the account sent or received a laundering transfer that day. Say "accounts
involved in laundering", not "mules": the labels do not say who is a mule.

## Integrity rules (change only with Zayyan's explicit yes)
1. HI-Small test and stress days (Sep 9-18) are closed for good. Never score them again, never use
   their results to choose anything, never call them a clean test for a new model.
2. Release 1 results, frozen models and logs are history. Never edit them. A correction is added
   beside the original, with a date.
3. A row's features use only data up to the end of its day. Anything learned from data (scaling,
   rates, bins, settings) is fitted on training days only, inside each fold.
4. Never a model input: account, bank or node id; the date or day number; the hub flag; pattern tags;
   anything derived from labels, including a partner's label.
5. A final test is opened once, after the recipe is committed and Zayyan says yes. Log the opening.
   Each dataset has its own opening log.
6. Synthetic data only. No client material, secrets, real account ids or raw rows in tracked files.
7. Ask first, each time: push, install, download, paid service. Never force-push without a separate yes.

## Honest claims
- Say "evaluated on a public synthetic benchmark". Never "production-ready" or real-bank claims.
- Every number comes from a saved result or a cited source. Label estimates.
- Report PR-AUC with its range, results per day, precision and recall at a daily alert budget, and F1.
  Never accuracy.
- No comparison with published results unless unit, labels, split and metric match.
- Compared models get the same days, labels and number of distinct settings.
- Ranges redraw rings, not single accounts. Show seeds and days separately.
- Always report the GNN. The headline is the simplest model the evidence supports.
- "Found no sign of leakage", never "proved".

## How we work
- Zayyan decides scope, money and publishing. Inside an approved step, make the technical choices and
  say why. If evidence contradicts a rule or a past decision, say so.
- Explain each decision and new idea in plain words before the code.
- Small commits on main, one concern each. This file wins over plugins and skills.
- Write a failing test first for leakage, metrics, scoring and bug fixes. Read real outputs too: a
  passing scorer is not proof.
- One home per fact: numbers in docs/results/, decisions in docs/DECISIONS.md, open work in
  docs/TASKS.md, versions in pyproject.toml, licences in docs/licences.md.
- After any download: check size, licence, row counts and column names before use.
- When finished work is not pushed yet, make a git bundle in C:\mulewatch-bundles.

## Commands
- Tests: `.venv/Scripts/python.exe -m pytest`
- Before asking to push: `scripts/prepush_check.py`, `scripts/check_protected.py`,
  `scripts/check_public_ids.py`

## Traps
- Laptop: RTX 5060 8 GB, 16 GB RAM, native Windows. GPU peaks above 6.5 GB do not really fit.
- Quit Ollama before GNN work or the full test run; the GPU guard refuses otherwise.
- LightGBM with class weights needs `boost_from_average=False`, or its scores explode.
- Keep the GNN's last layer in 32-bit, or scores tie.
- Set MLFLOW_DISABLE_TELEMETRY before importing mlflow. Keep LangSmith tracing off.
- The service and investigator use 127.0.0.1 only and serve Sep 3-8 only.
