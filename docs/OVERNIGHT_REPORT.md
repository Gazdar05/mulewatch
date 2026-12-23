# Overnight report, 2026-12-23

Work in progress. The morning summary goes at the top when the work is done.

## Corrections to the instructions
- The laptop had not restarted: Windows reports the last start as Dec 11. Training did not need a restart.
- `docs/OVERNIGHT_NOTE.md` is an older note (release 1); this file is new.
- `wsl --shutdown` was not used: a ScamCheck database is running inside WSL.
- No single column failed a leak check. The check that failed is the shuffled-label check of the trees (DECISIONS.md, 2026-12-23).

## Where the work is
- Training: folder `mulewatch`, branch `overnight-2026-12-23`, log `data/hi_medium/overnight.log` (`.state`, `.memory.csv` beside it).
- Everything else: folder `mulewatch-build`, branch `overnight-2026-12-23-build`, merged into the first branch after training.
- `main` is untouched.

## To resume if this session is cut off
1. `cat data/hi_medium/overnight.log.state`. If it is not running and not `ALL DONE`, start it again (it continues from the last epoch):
   `python scripts/run_guarded.py data/hi_medium/overnight.log "scripts/hi_medium_gnn.py fit" "scripts/hi_medium_gnn.py shuffled"`
2. After `ALL DONE`: merge the build branch, then `scripts/hi_medium_freeze.py freeze`, `... compare`, commit, `scripts/hi_medium_test.py rehearse`.
3. Never run `scripts/hi_medium_test.py open` without Zayyan's separate yes.

## Unfinished work, in order
| # | What | State |
|---|---|---|
| 1 | GNN seeds 0-2 and 3 shuffled runs | done; shuffled check passed (3 runs) |
| 2 | Lengths, cut-offs, checksums (recipe step 5) | done, `docs/hi_medium_frozen.json` |
| 3 | Set-up comparison of the three recipes with ranges | done, in `docs/model_card_v3.md` |
| 4 | Rehearse the test-day code on Sep 9-11 | done: identical, at the third try |
| 5 | Test-opening checklist | done |
| 6 | Audit finding 16 and other gaps in tests and CI | CI limits done; GNN tests in CI still need a yes (plan item M) |
| 7 | Investigator v2 (plan step 9) | built and measured on development questions; held-out questions unused, waiting for 20 from Zayyan |
| 8 | Demo export (plan step 10) | built; public file refused, needs a decision |
| 9 | Senior review of the whole system | done, list below |
| 10 | Frontend: one draft screen | only if 1-9 are done |

## Senior review: problems ranked by impact
| # | Problem | State |
|---|---|---|
| 1 | GNN training leaked memory and could not finish on this laptop | fixed, same scores on HI-Small |
| 2 | Investigator v2 could answer about the wrong account | fixed for every router |
| 3 | The one test-day run had no code, no rehearsal and no protection against running twice | written and tested on toy data; rehearsed: identical |
| 4 | The public-id check did not know HI-Medium's accounts | fixed |
| 5 | Nothing guarded release 1's result files or the sealed days | fixed (`check_protected.py`) |
| 6 | Any host name could reach the local service (DNS rebinding) | fixed |
| 7 | A public demo could be linked back to single accounts | refused by the export; needs Zayyan's decision |
| 8 | The GNN is never tested in CI: 66 tests skip there | open, needs a yes (PyTorch for CPU in CI) |
| 9 | The shuffled-label line sits inside the noise | open on purpose: the recipe is frozen. A better line belongs in release 3 |
| 10 | The service cannot tell you when it fails or slows down | fixed (`/metrics`) |
| 11 | No drift report for HI-Medium | done |
| 12 | Yesterday's labels are assumed known today | open, a limit of the design (release 3, idea 1) |
| 13 | Package used but not declared; CI without rights limits or time limit | fixed |

## Log
- 06:03 Machine and git checked. Memory leak in the GNN training found and fixed (`7abd769`); last night's "no leak" was wrong.
- 06:08 Test-day code written: `src/mulewatch/opening.py`, `scripts/hi_medium_freeze.py`, `scripts/hi_medium_test.py`. 14 tests; 11 of 12 planted bugs caught at first, the missed one now has a test.
- 06:20 Training confirmed resumed at epoch 22 (not restarted). Investigator v2 built: 100 frozen questions, request form, keyword router, answers written by code. Development: 38 then 40 of 40 (not a result). Planted bugs: 9 of 12 caught at first; the last missed one (sent and received swapped) needed a second test.
- 06:25 The public-id check knew only HI-Small's ids; it now covers HI-Medium too (2 million more). Both pass. Demo export built. The public version is refused: 25 of 51 cases could be linked back to one account.
- 06:30 Protection script now also guards release 1's result files (unchanged since the tag), the frozen recipe and the sealed days. Data card covers HI-Medium; model card v3 drafted with test numbers "pending"; quoted numbers are tested against the files. That test found a small error of mine: the shuffled-label line is 0.01077, not 0.01075 (verdict unchanged: failed).
- 06:35 `scripts/ask.py` (questions in the terminal) and a read-only `/ask` route for the frontend. Checklist for the test opening written.
- 06:35 Senior review, fixed so far: (1) the local service answered any host name, so a hostile web page could have read it through DNS rebinding: now refused; (2) no monitoring of the running service: `/metrics` counts answers, refusals and failures, never an account or a question; (3) CI jobs had default rights and no time limit; (4) no drift report for HI-Medium: written, without labels, runs after training. Linter findings: no real bug.
- 06:35 Copy of CI (fresh clone, no tags, no data, PyTorch hidden): 887 passed, 66 skipped. This was before the `/ask` route; the full suite still has to run after training.
- 06:39 Investigator v2: random questions showed it could answer about the wrong account ("account 17" read as place 17, "twenty-first" as 1, and five more kinds). Fixed for every router, 23 new tests. Not re-scored on the development questions: its 3 rounds are used.
- 06:43 Demo export of the model comparison and leak checks (failed ones shown as FAILED, unmeasured ones as pending). 18 more planted bugs: 16 caught at first, the two missed ones now have tests. 2,500 extreme requests to the service: no failure (code 500). README has a no-download way to try the service, followed as written.
- 06:44 GNN seed 0 finished all 40 epochs (set-up PR-AUC averages at 10, 20 and 40 epochs: 0.602, 0.615, 0.588; not a result). Seed 1 started. `psutil` was used but not declared: CI would have skipped the memory-guard tests without saying so. Declared, installed in CI, and a test now finds undeclared packages.
- 06:46 Test-day run keeps the laptop awake. Diagnosis for the GNN's shuffled check is ready in case it fails. One commit went in with a failing test (wrong name in the test); fixed in the next commit.
- 08:45 All 3 GNN seeds trained. Averages over seeds and set-up days at 10, 20 and 40 epochs: 0.586, 0.609, 0.602, so the frozen rule gives 20 epochs. The step's memory crept up from about 6 to 10.5 GB over the three seeds (guard: 12 GB), so a small leak is left; it did not stop anything. The 3 shuffled-label runs started in a fresh process.
- 10:13 Shuffled runs finished: average 0.0086 (line 0.0108), highest 0.0128, lowest real GNN 0.689: passed. Build branch merged into `overnight-2026-12-23`.
- 10:20 Lengths frozen by the recipe's rule: both trees 600 rounds, GNN 20 epochs. Every saved score gave its logged number again. Checksums of the 9 models committed. I first wrote 0.689 down as an average; the document test caught it, corrected.
- 10:30 Set-up comparison (not a result): partner tree beats the repaired tree on all 3 days; GNN minus partner tree +0.007 (+0.002 to +0.011) but only 2 of 3 days won, so "no clear difference" by the frozen rule. Tables are made from the files (`scripts/results_tables.py`).
- 10:39 **The first rehearsal crashed** after scoring: scores were saved under one file name and looked for under another. On the real opening this would have crashed after the labels were read. Fixed in `89dd952` with a test that failed first. Rehearsal started again.
- 11:06 Second rehearsal: verdict "DIFFERENT". All PR-AUCs equalled the logged ones; the comparison itself had selected no rows (a date compared with text). Fixed without making it milder, tested. Third rehearsal started from the beginning.
- 11:25 My slip: one commit (demo results, training length) went in with 7 failing tests, because I committed in the same step as the edit. Fixed in the next commit. The shuffled trees were trained for 150 rounds, not the final 600; the card now says so.
- 11:31 **Third rehearsal passed**: 12 data checks and 27 scores identical (difference 0), tables identical byte for byte, 23 minutes, 6.4 GB.
- 11:36 Drift report: Friday Sep 9 was an unusual day (10 of 86 columns with a large shift). Nothing changes in the recipe; the model card now says the level of the test scores is hard to predict.
- 11:45 Full test suite on the merged branch: **1,017 passed, 0 failed, 0 skipped**. Pre-push check (clean copy: 953 passed, 61 skipped because data and models are not there), protected files and public ids: all pass. Service and assistant tried on the real saved scores: answers, reasons and refusals (Sep 12, weather, foreign host name) as intended.
- 11:42 Pushed the new branch `overnight-2026-12-23` (not `main`). Bundle in `C:\mulewatch-bundles`.
- 11:43 Investigator v2 with the local language model as router: 33 of 40 development questions, against 38 (first round) and 40 (after tuning) for the keyword rules. The keyword rules stay. Ollama was started by me and stopped again.
- 12:20 **CI failed on the first push**: tests passed, the container job did not. My new `/ask` route read a file that the container does not have. Reproduced with a local image, fixed without loosening the rule "no docs in the image", two new tests. The rebuilt container passes every CI step locally.
