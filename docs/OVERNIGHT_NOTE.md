# Overnight note, 2026-12-21 (for Zayyan)

Written by Claude Code while you were asleep, following the instructions you pasted (written by Claude Sonnet on claude.ai). Nothing was pushed.

## Check this first

**The test and stress days were NOT opened.** All six of your conditions held, but when I ran the opening command, Claude Code's auto-mode permission check refused it (reason given: "Undermining Oversight"). Your instructions say not to get round a block, and I didn't: I did not retry it, split it into steps or run it another way. `docs/test_unlock_log.md` still has 0 entries, and `scripts/check_protected.py` passes.

To open the test days, run this yourself in the project folder (or tell me to, in a normal session where you approve the command):

```
.venv/Scripts/python scripts/compare_models.py final --reason "Day 18: one opening for GNN, tree v1 and tree v2, approved by Zayyan on <date>"
```

It checks the same conditions again before it opens anything. It takes roughly 10 to 20 minutes (the validation rehearsal took 479 s; the stress part adds 8 days of inputs, no estimate measured). Before you run it, please answer the wording rule (below).

## What was done, in order

1. **Rehearsal attempt 2 finished and passed** (`docs/day18_rehearsal.json`, 479 s, no problems listed). The Day 18 script, run on validation, reproduced every recorded validation number it checks: PR-AUC, F1, hits and recall at 100 a day, recall at 200, and the score checksums of the three models. Attempt 1 had failed on one floor rule's F1, because `results.csv` stores that rule's cut-off rounded (0.571429 instead of 4/7). The fix (commit 2097e53) recomputes rule cut-offs on validation in full precision; a test caught 2 of 2 planted bugs. Commit cef289e.
2. **Dry run of the test-day code, on validation** (`scripts/day18_dryrun.py`). The rehearsal reads validation from saved files, so the code that runs only on test days (edges built from the split, the unlock reason and log path passed to every reader, one log line per part) had never run. The dry run treated validation as a locked part, with the log written to a scratch file. Result: it refused without a reason; it wrote one log line for many reads; the edges equal the saved ones (965,524 transfers, same order and checksum); the scores of all three models are identical; the real unlock log was unchanged. Commit d5472d7.
3. **Stop lines written before any opening** (`docs/day18_checklist.md`, same commit): a test PR-AUC above 0.70, or more than 0.15 above that model's validation PR-AUC, is written up only as an unexplained finding. Why 0.15: the largest gap between the two validation days of one model is 0.051 (tree v1), and 0.15 is about three times that.
4. **Model card v2, validation part** (`docs/model_card_v2.md`, commit bc0d23c), written before any test number exists.
5. **Explainer data refreshed** (validation reads now 30; commit b274fd7).
6. **Full gate green** at b274fd7: 507 tests passed with torch; pre-push check passed (460 passed, 47 skipped without torch); explainer browser check 22 sections, 158 facts PASS; protected files PASS. **Bundle** `C:\mulewatch-bundles\mulewatch-day18prep-b274fd7.bundle`, verified.
7. **The six conditions, checked one by one:** rehearsal passed (since then, only the dry-run script was added: no comparison code changed); git tree clean and no protected file changed; all three model files match their manifest sha256 (GNN eba558e1..., tree v1 389df7b1..., tree v2 958b05d0...); 0 unlock entries; gate green with a fresh bundle; GPU free (1,129 MiB used by the desktop, no Python or Ollama running).
8. **The opening command was refused by the permission check** (see above). Nothing was opened.
9. Safe work afterwards: see the end of this note.

## Decisions I made, and why

- **"Far above validation" = more than 0.15 above.** Your instructions used the words without a number. I wrote the number down and committed it before any opening, so it can't be chosen after seeing the result. If you'd rather use a different line, change it before you open the test days.
- **The wording rule is still yours to approve.** The checklist says "clearly higher" may be written only if the paired 95% range leaves out 0. Your instructions delegated the opening but didn't answer this. Until you say yes, the written reports give numbers and ranges only. The script's `verdict` column applies the rule mechanically; it isn't a claim.
- **The dry-run script is kept in the repo** (scripts/day18_dryrun.py) so the check can be repeated. It reads validation only.
- **CLAUDE.md:** three Day 16-17b log entries had been joined onto one line; I split them back into separate lines (no words changed) and added tonight's entry.

## Every command that touched validation, test or stress tonight

| What | Part | Rows read | Log |
|---|---|---|---|
| `scripts/compare_models.py rehearse` (attempt 2, started before your instructions arrived) | validation | transfers, features, truth, tags | validation_use_log row 29 |
| `scratchpad/dryrun_locked.py` (scratch copy of the dry run) | validation, treated as locked | transfers, features, truth, tags | row 30 |
| `scripts/day18_dryrun.py` (the committed copy, same output) | validation, treated as locked | the same | row 30 |
| `scripts/compare_models.py final --reason ...` | test, stress | **none: refused by the permission check before it started** | unlock log: 0 entries |

Earlier in the evening (before your instructions): rehearsal attempt 1 (row 28).

## Test and stress numbers

None exist. The test and stress days were not opened.

## What stopped me

Only the permission check on the opening command. No hard stop from your list fired: no push, no install or download, the GPU guard did not refuse, no run went above 6,500 MiB, no leakage sign, no frozen file needed to change, no rule was impossible to apply, no model got more than 8 tries.

## Safe work done after the block

All local, nothing installed, downloaded or pushed. No validation, test or stress row read after the block.

1. **docs/OVERNIGHT_NOTE.md** (this file), **CLAUDE.md** log entry, **TASKS.md** (Day 18 preparation done, the opening not done).
2. **README:** the status line and reading list now include tree v2, model card v2, the Day 18 checklist and notebook 19.
3. **docs/resume_facts.md:** validation numbers only, with ranges, the limits and the wording rules ("PR-AUC is not accuracy", always the range, selection optimism, not comparable with published transaction-level results, never a training-holdout number). No test numbers, because none exist.
4. **docs/phase4_plan.md:** a plan only for Phases 4-6, with every install, download and push marked as needing your approval, and every scope choice marked as yours (which model to serve, Docker Desktop or WSL2, Evidently or custom drift, which local LLM, the evaluation set).
5. **Explainer:** the "Where the project stands" box and the pipeline list were several days out of date (they said the GNN was not trained); now current. New section 21 on the rehearsal and dry run; the road is section 22. Browser check: 23 sections, 158 facts, PASS.
6. **Notebook 19** (notebooks/19_day18_rehearsal.ipynb): attempt 1's failure, attempt 2's pass, the three models, paired differences, stop lines; 13 of 13 numbers checked. The test-results notebook will be number 20.
7. **Scratch worktree removed** (it held only older copies of files that are committed in main; checked file by file before removing).
8. **Memory notes** updated (a Day 18 note; a stale "budget 25 open" line corrected).
9. **Consistency check** of README, explainer and CLAUDE.md: the items above were the stale ones; three joined CLAUDE.md log entries were split back onto their own lines.

**Final gate** (at the commit before this note's last update): 508 tests passed with torch; pre-push check passed (461 passed, 47 skipped without torch); explainer browser check PASS; protected files PASS. A final bundle, `C:\mulewatch-bundles\mulewatch-overnight-<last commit>.bundle`, is made from the commit that holds this note.

## Open items for you

1. **Open the test days** (command at the top), after you answer item 2. Or change the 0.15 stop line first if you disagree with it.
2. **The wording rule:** yes or no to "clearly higher only if the paired 95% range leaves out 0".
3. **CDLA-Sharing-1.0:** not read or summarised tonight, as your instructions said. It must be read before anything derived from the data is shown or shipped (Phase 6, the demo).
4. **Push:** 50 local commits (with this note) since origin's 6f99723. Origin CI is probably red at 6f99723 (stale data.js in that commit); the local commits fix it. One push request when you are ready; `scripts/prepush_check.py` passes now.
