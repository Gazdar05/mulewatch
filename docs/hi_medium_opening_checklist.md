# Opening the HI-Medium test days (Sep 12-16): checklist

**Used up, 2026-12-24.** The days were opened once with Zayyan's yes; the result is in the [model card](model_card_v3.md). They may not be opened again. The rest of this page is as it was read before the opening.

## 1. Before
- [x] GNN training and its shuffled check are finished and logged.
- [x] `docs/hi_medium_frozen.json` is committed: training lengths, F1 cut-offs, sha256 of the 9 model files, GNN scaling.
- [x] The rehearsal on Sep 9-11 gives the saved numbers: 9 models, 3 days, largest difference 0 (`docs/results/hi_medium_rehearsal.csv`). It took 23 minutes and 6.4 GB of memory. The first two tries failed on faults in the script, now fixed (DECISIONS.md).
- [ ] The code of the test run is still the rehearsed code: `git diff --stat 2b8ca70 HEAD -- src scripts configs` shows no file the run uses (on 2026-12-23 only the demo export and the investigator's `checker.py` with its rules, which it does not use). If it does, rehearse again: `python scripts/hi_medium_test.py rehearse`.
- [ ] Full test suite, `prepush_check.py`, `check_protected.py`, `check_public_ids.py` pass on the commit that will run.
- [ ] `python scripts/hi_medium_test.py check` prints "everything is frozen and unchanged".
- [ ] Ollama is closed, the laptop is plugged in, other heavy programs are closed, 15 GB of disk is free.

## 2. The command
```
python scripts/hi_medium_test.py open --yes "<Zayyan's own words>"
```
It writes one line to `docs/hi_medium_opening_log.md` **before** it reads a label, scores all nine models, and shows numbers only at the end. It refuses to run if a model, the raw data, the recipe, the hub list or the code changed, and it refuses a second run once a result exists. If it crashes before any score is shown, only the same code may run again, with `--again "<reason>"`, and that is logged too.


The ranges at the end take about 30-40 minutes on their own (estimate from a timing on made-up data), with nothing printed meanwhile. Do not stop it.

## 3. What is decided already (docs/hi_medium_recipe.md)
- **"Clearly beats"** = the ring-based range of the average daily difference is above 0 **and** at least 4 of 5 days are won.
- The partner tree is the tree candidate if it clearly beats the repaired tree; otherwise the repaired tree is.
- The GNN is the headline only if it clearly beats the partner tree (and the repaired tree, if that is the candidate).
- Otherwise the tree candidate is the headline, with the words **"no clear difference"**, or "the tree is clearly higher" if the whole range is below 0.
- All three recipes are published, whatever comes out. Nothing is tuned, dropped or re-run afterwards.

## 4. Stop lines
- **Any PR-AUC above 0.80** is a finding to explain, not a result.
- Opened labels that do not fit the database row by row stop the run before anything is scored.

## 5. Words
Say "evaluated on a public synthetic benchmark", "accounts involved in laundering", "found no sign of leakage". Never "proved", "mules", "production-ready", accuracy, or a comparison with HI-Small scores or published papers.

## 6. After
Both done 2026-12-24 (opening commit 610842f).
- [x] Set `HI_MEDIUM_OPENED = True` in `scripts/check_protected.py`, in the same commit as the opening log and the result files. Not earlier: if the run has to start again after a crash, the code must be the same.
- [x] Fill in the model card, README and demo files from the result files, whatever they show.

## 7. Open risks
1. **The tree shuffled-label check failed as written** (0.01111 against 0.01077). Its cause is understood and the line was not moved, but a reader may still object.
2. **F1 may look poor:** its cut-off comes from Friday to Sunday and is used from Monday to Friday.
3. **Friday Sep 16** has 3.0 million transfers, more than any learning day.
4. **Age:** the models learned until Sep 8 and are used up to eight days later.
5. **Same simulator** as HI-Small, so a good result says nothing about a real bank.
6. **The level is hard to predict:** the test days are Monday to Friday. The only working day among the set-up days (Friday Sep 9) scored 0.45 to 0.46 for the partner tree and the GNN, the weekend 0.67 to 0.70. That Friday was unusual (1.39 million active accounts, 10 of 86 columns with a large shift). Friday Sep 16 may look the same.
7. If set-up scores and test scores differ a lot, both are reported. The set-up days chose lengths and cut-offs, so they flatter the models a little.
