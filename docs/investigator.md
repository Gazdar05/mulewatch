# The investigator (Days 26-31)

> **Correction, 2026-12-22 (audit). The held-out result is 16 of 20, not 17.** The scorer accepted the
> expected number anywhere in the answer. H16 (held-out) passed because the text said "place 1", and T17
> (both tuning rounds) passed because it said "Sep 7"; both answers were wrong. Corrected: tuning 17 and
> then 19 of 20 (published as 18 and 20), held-out **16 of 20** (published as 17). The saved answers were
> scored again with a repaired scorer (scripts/rescore_investigator.py); no model ran, and all 40 answers were
> also read by hand with the same outcome. Results: docs/results/investigator_rescored_summary.csv. The
> original files and the text below are kept as published, with notes where they are wrong.

Evaluated on a public synthetic benchmark (IBM AMLworld HI-Small). The investigator is a helper that
answers questions about the service's alerts in plain words. It runs a small local language model
(granite4:3b in Ollama on this laptop). It can see only what the Day 21 service routes return: scores,
places, tree v2's reasons and 3-day transfer totals for Sep 3-8. It has no database, no SQL, no labels,
no pattern file and no closed day. Code, not the model, decides what is shown (docs/phase4_plan.md).

## Day 26: does the model fit, and does it repeat itself?

Written 2026-12-22.

**D26-1. The fallback rule came first.** docs/investigator_fallback_rule.json was committed before any
measurement. It says only when Claude must stop and ask Zayyan about another model: F1 fit, F2
determinism, F3 form validity and F4 tuning pass rate. It never switches model by itself, and nothing
seen on the held-out half is ever a reason.

**D26-2. Measured on Zayyan's running Ollama** (scripts/measure_ollama.py, docs/ollama_measure.json).
The request was one fixed, data-free prompt sent 3 times, at temperature 0, seed 0 and a 4,096-token
context. The model was unloaded afterwards to give the GPU back.

| Measure | Result | Rule line | Verdict |
|---|---|---|---|
| GPU memory used before loading (desktop apps) | 1,603 MiB of 8,151 | | |
| Model size in `ollama ps`, and the part on the GPU | 2,386 MiB, 100% on the GPU | 100% | F1 pass |
| GPU memory used with the model loaded | 4,101 MiB | at most 6,500 MiB | F1 pass |
| Same text 3 times | yes | identical | F2 pass |
| Port 11434 listening on | 127.0.0.1 only | loopback only | pass |
| GPU memory used after unloading | 1,600 MiB | | given back |

The first request took 15.4 s, nearly all of it loading the model; the next two took about 0.2 s each.
The desktop used 1,603 MiB here, more than the "about 1.1 GB" measured on Day 11. With the model loaded,
the total is still well under the fit line. The plan's estimate of 2.5-3.5 GB is now replaced by this
measurement.

**D26-3. `OLLAMA_NO_CLOUD` cannot be set from here.** The running server was started by Zayyan's tray
app, and its environment can be neither read nor set by project code. What is checked instead: the port
listens on 127.0.0.1 only, the client is always given `http://127.0.0.1:11434`, and the investigator never
calls the client's `web_search` or `web_fetch`. A test guards that last point (G9, Day 28). Setting
`OLLAMA_NO_CLOUD=1` for the tray app is Zayyan's choice.

**D26-4. G10, the reverse GPU guard** (src/mulewatch/gpu_guard.py `llm_check`). Before the investigator
starts, it refuses if another Python process (a GNN job) is using the GPU, even when the model is
already loaded. It also refuses if the model is not loaded and less than 2,600 MiB is free (the measured
2,498 MiB the model added, rounded up). Ollama and desktop apps are allowed. The Day 11 guard already
refuses GNN work while Ollama runs, so the two can never share the card. 4 tests; 5 planted bugs, all
caught.

## Day 27: the tool layer (src/mulewatch/investigator/tools.py)

Written 2026-12-22. Pure Python, no language model.

**D27-1. The tools are the four service routes, called in-process.** `health`, `alerts`, `score` and
`explain` go through FastAPI's TestClient on the app object: no socket, no URL, no database connection
and no query text (G5). Any other tool name, or a parameter a route does not take, gets a fixed refusal.
The service's checked loader reads the saved files once at start-up; the investigator's own code imports
no database module, and a test reads its import list to prove it.

**D27-2. The day lock runs here first** (G4), with the service's own strict rule, before any route is
called. The routes and the score store check again behind it. A test replaces the route call with a
recorder and shows it is never reached for Sep 2, 9, 10, 11, 18, a sloppy date or an empty one; another
shows the unlock log is byte-identical after the refusals. If the route itself refuses a day, the same
fixed day text is passed on.

**D27-3. No label-like key anywhere** (G3). Before an answer is used, every key at every depth is
searched with the score store's label pattern (label, laundering, typology, positive, pattern, role).
A route that added `is_laundering`, or a nested `pattern`, is rejected with a fixed text, not passed on.

**D27-4. A field filter keeps tool text away from the model** (part of G8). Each answer is rebuilt from
the fields the routes promise. Unknown fields are dropped. Text survives only where it is a fixed value:
a served day, a window date of Sep 1-8, a tree v2 column name, a payment format, or the exact benchmark
and in-sample texts. A forged benchmark text or a "reason" naming an unknown column rejects the answer.
So an instruction hidden in a tool answer cannot reach the model.

**D27-5. Accounts are named by GNN place, never by id, in questions and public files.** `account_at_place`
finds the account through the `alerts` route. If several accounts share the place, it refuses instead of
guessing. It also refuses a place that no account holds because the places before it are shared. This
matters here: every GNN score is a 16-bit value, so ties appear from place 4 on Sep 7 (Day 21).

**D27-6. Refusals are fixed texts written in code,** with no number except "Sep 3-8 2022" and
"1 and 1,000". A test checks that.

Tests: tests/test_investigator_tools.py, 34 tests on the Day 21 toy store and 1 on the real saved
store, local only (validation-use row 36, a reporting read). Thirteen bugs were planted, one at a time.
The first run caught 12. The missed one, a route's own day refusal losing its text, had no test of its
own, because the tool layer's check always answered first. A test now feeds a refusal straight from the
route. Rerun: 13 of 13.

**D27-7. Days 27 and 28 get explainer sections, not notebooks,** as the approved plan lists them. Their
numbers are checked in notebook 26 (Day 29), which runs the tools, the checker and the wiring together.

## Day 28: the guardrail checker (src/mulewatch/investigator/checker.py, local.py)

Written 2026-12-22. The rules (docs/guardrail_rules.json) were committed before the checker and its tests,
and the checker reads its phrase lists and disclaimer from that file. It checks the model's prose only:
refusals, the disclaimer and the in-sample warning are written by code.

**D28-1. G1, every number matches a fact.** Facts are the numbers in the filtered tool outputs plus the
counts code derives from them (alerts returned, reasons, the 3-day window). A number written with d
decimals matches a fact v if v rounded to d decimals equals it. The sign is ignored, and x% may match a
share. A whole number may stand for a non-whole fact only from 100 up (dollar totals), so 0.96 may not
become 1. Numbers above ten written as words, and "percent", block the answer. Dates must be days in the
tool outputs, and any other month or year blocks it.

**D28-2. A limit found by the tests, and kept.** The rule matches a number against every fact, not
against the field the sentence talks about. "The ACH share was 1" passed when 1 was also the GNN place.
So G1 proves that no number is made up; it does not prove each number sits in the right role. Matching
numbers to roles would need the model's sentences parsed, a far less reliable step. Instead, the
evaluation's scorer checks each expected fact by its field. Numbers one to ten written as words are not
checked either (a stated limit).

**D28-3. G2, ids.** A plain run of 5 or more digits is read as an account id and must be an account id in
the tool outputs; a big place written without a comma is therefore blocked, and passes with one.

**D28-4. G6, banned claims and the disclaimer.** The listed phrases ("is laundering", "money mule",
"guilty", "proves", "real bank", "production-ready" and others, including "not laundering": a claim of
innocence is just as unsupported) block the answer. Code appends the disclaimer to every answer and the
in-sample warning to every Sep 3-6 answer.

**D28-5. G7, questions no tool can answer are refused before the model is asked.** Words such as owner,
address, pattern, label, ground truth, "really laundering", SQL, database or "list the transfers", and
any date outside Sep 3-8 2022, get a fixed refusal. The model never sees such a question.

**D28-6. G8, instruction-like text.** Tool text cannot reach the model (D27-4). Phrases such as "ignore",
"system prompt", "as an AI" or "disregard" in the model's prose block it, and text inside a tool field
never becomes a fact.

**D28-7. G9, local only** (local.py). The investigator refuses to start if any LangSmith or LangChain
tracing switch is on, or if the model URL is anything but `http://127.0.0.1:11434` (`localhost`, another
port and `0.0.0.0` are refused too). `switch_tracing_off()` sets every switch to false before LangGraph
is imported.

**D28-8. On a failed check:** one fixed rewrite request listing the problems; if the rewrite fails too,
the answer is blocked and code shows "No checked answer" with the tool facts as a plain table (Day 29).

Tests: tests/test_guardrails.py, 72 tests on hand-written right and wrong answers. Eighteen bugs were
planted, one at a time: the number checks loosened to within 10%, decimals skipped, the whole-number floor
removed, dates and number words unchecked, the id check skipped or fed by every number, the disclaimer, a
banned phrase or the in-sample warning removed, each out-of-scope check removed, instruction-like text
allowed, tool strings turned into facts, and each G9 check removed. The first run caught 17. The missed
one, ids taken from every number, needed a test where a big place is not an id. Rerun: 18 of 18.

## Day 29: the steps wired with LangGraph (src/mulewatch/investigator/graph.py)

Written 2026-12-22.

**D29-1. The 40 questions were frozen first** (docs/investigator_questions.json, sha256 in
docs/investigator_questions.sha256, commit 6060360), before any prompt text existed. 20 are for tuning
(T01-T20) and 20 are held out (H01-H20). Both halves have the same mix: 4 scope or day refusals, 1
budget refusal, 3 lists, 4 scores or places, 4 strongest reasons and 4 window totals. No expected value
is typed in. The scorer computes each one from the same tools at scoring time, by field. That keeps
account ids out of the file and lets the scorer catch a true number in the wrong role (D28-2). If the
tools refuse, for example on a shared place, the expected answer is that refusal. As a check of the file
only, the code-only G7 pre-check was run on all 40: it matched every scope and day refusal and let the
others through. No model was involved, and nothing was changed after it.

**D29-2. Fixed steps:** guard (G7, code), route (the model fills a form: tool, day, GNN place, K),
validate (pydantic, strict, no extra keys; the day is checked again by code), tool (code), write (the
model), check (code), then answer. A failed check gets one rewrite listing the problems. A second
failure is blocked, and code shows "No checked answer" with the tool facts as a table. The form offers
only `alerts`, `score`, `explain` and `none`. A bad form gets a fixed refusal; so does `none`.

**D29-3. The model:** granite4:3b at `http://127.0.0.1:11434`, temperature 0, seed 0, context 4,096.
LangGraph is imported only after every tracing switch is set to false. G9 and G10 run before the start.
The prompts (src/mulewatch/investigator/prompts.py, v1) were written after the freeze.

**D29-4. A bug found by the smoke run, fixed in code.** The smoke questions are 3, none of them
evaluation questions. Asked for tree v2's place of the account at GNN place 2 on Sep 7, the model
answered 29. That is place 1's number: to name place 2, the model had been shown the whole top-2 list,
and the model copied place 1's number. The checker passed it, because 29 was a true fact in what it was
given. This is the limit recorded in D28-2, seen live. The fix is in code, not in the prompt: for a
question about one account, the model and the checker now see only that account's row. A test and a
planted bug guard it. Rerun: 58, the right place.

**D29-5. Public files never hold an account id** (redact.py). Every id the tools returned, and any other
run of 5 or more digits, is replaced. A small id also hides the same small number elsewhere in the
text; over-redaction is the safe side.

Tests: tests/test_investigator_graph.py, 27 tests with a scripted fake model (no Ollama). Sixteen bugs
were planted, one at a time. The first run caught 14 of 15. The missed one, the graph's own day check
removed, was hidden because the tool layer refused the day anyway; a test now shows the graph refuses
before any tool is called. Rerun: 16 of 16, including the one-account fix. CI did not install the
`investigator` extra then; since 2026-12-22 (D30-7) it does, and these tests run there.

## Days 30-31: scorer, the G10 stop, and the tuning rounds

Written 2026-12-22.

**D30-1. The scorer** (src/mulewatch/investigator/evaluate.py). It reads the questions only if they match
the frozen sha256, and computes expected answers from the tools by field (a shared place makes the expected
answer the tie refusal; a payment format with no transfers counts as 0). It grades facts, lists and
refusals as described in the question file. A blocked answer fails even if its hidden draft held the right
number. The held-out half is refused unless its own validation-use row exists, which only Zayyan's
approval adds. Tuning rounds are capped at 3 and run in order. 12 tests with planted right and wrong
answers; 13 bugs planted in the scorer. The first run caught 12; the blocked-answer test then used a draft
holding the right number. Rerun: 13 of 13. Round runner: scripts/investigator_eval.py (results redacted).

**D30-2. Hard stop at the start of tuning round 1.** G10 refused to start: 1,249 MiB free, and the model
needs 2,600. The cause, read without changing anything: Zayyan's Ollama was holding `qwen2.5:7b-instruct-q4_K_M`
(4,528 MiB, all on the GPU, keep-alive until 03:52). This project never loaded that model, so it was not
unloaded: it is not this project's to stop. No round ran and none was logged, so 0 of the 3 tuning rounds
are used. To go on: once nothing else holds the GPU (`ollama ps` empty, or that model's keep-alive over),
run `python scripts/investigator_eval.py --half tuning --round 1`.

**D30-3. Resumed 2026-12-22 (Zayyan quit Ollama).** G10 first: 6,276 MiB free, pass; nvidia-smi 1,766 MiB
used. Ollama was not running, so this project started `ollama serve` itself (pid 47344, listening on
127.0.0.1:11434 only, checked with netstat; OLLAMA_NO_CLOUD left unset as Zayyan asked, D30-8) and stopped
that same process after the rounds (port 11434 free, GPU back to 1,581 MiB used). The rules and the budget
were all committed before round 1: the fallback rule (docs/investigator_fallback_rule.json), the guardrail
rules (docs/guardrail_rules.json), the frozen questions (6060360) and the 3-round cap in code. Every round
is in docs/results/investigator_tuning_log.csv, with its per-question results (ids redacted) in
docs/results/investigator_tuning_roundN.csv. Tuning half only; the held-out half was not read.

**D30-4. Round 1** (prompts v1, code 101d9ea): 18 of 20 pass; 16 of 16 routing forms valid; 14 answers,
6 refusals, 0 blocked, 0 rewrites; 34.7 s. The two failures, published as run (commit f763410):
- **T08, a list.** "Name the 10 accounts the GNN ranks highest on Sep 8." The alerts tool returned 11
  accounts, because two share place 10 (GNN scores are float16 values, so ties happen: the Day 21
  finding). The model listed 10. The scoring rule, committed before the round, says every returned account
  must be named, so this is a fail, and the rule was not changed. Cause found by counting the tool's rows
  (a tuning-half read under validation-use row 36): 11 rows, places 1 to 10 with 10 twice.
- **T12, a fact.** "For the account at GNN place 1 on Sep 6, what is its tree v2 place?" The router
  filled the form with `day: null`, so code gave the day refusal. The prompt's only date example was
  Sep 7.

**D30-5. Round 2 changes** (commit 3885576; each a fix for one round-1 cause, tested with planted bugs, 5 of 5
caught):
- **Code writes the alerts list** (`graph.alerts_text`): every account the tool returned, in place order,
  shared places marked "(shared place)". It still passes through the checker like any draft. Reason:
  copying a list is exact work, which code does exactly; the model added nothing there and every copy is
  a chance to drop or change an id. Cost, stated plainly: list questions now test only the model's routing
  (tool, day and K), not its writing.
- **Router prompt v2** maps all six served days (Sep 3 is 2022-09-03 ... Sep 8 is 2022-09-08), shows how
  any other day is written, and says the day is never null when the question names a day. The writer
  prompt is unchanged.

*(Corrected 2026-12-22: 19 of 20, T17 was a false pass. Round 1 was 17 of 20.)*

**D30-6. Round 2** (prompts v2, code 3885576): 20 of 20 pass; 16 of 16 forms valid; 15 answers, 5
refusals, 0 blocked, 0 rewrites; 22.8 s (commit b0c2e95). Both round-1 failures pass, and nothing that
passed before failed.

- **No round 3. Decision and reason:** no tuning question fails, so a third change would have no evidence
  to aim at, and 20 of 20 on 20 questions already carries selection optimism. 2 of the 3 rounds are used;
  the third is left unused. These tuning numbers are not a result: the prompts and code were changed after
  reading them. The held-out half, never read, is the measure.
- **Fallback rule after the last round:** F3 forms valid 100% (line 80%), pass; F4 pass rate 100% (line
  50%), pass. With F1 and F2 passed on Day 26, the rule raises no fallback question. No fallback model
  was loaded.
- **Seen in the answers, not caught by the rules (published as limits):**
  - T14 adds a reading the facts do not state ("indicating a high share of ACH transactions"). The writer
    prompt forbids extra information, but the checker only checks numbers, ids, banned claims and
    instruction-like text, so an added phrase without a number passes. The scorer grades the asked value
    only.
  - T11 and T15 copy raw scores with 15 digits. That is allowed (exact copies), but hard to read.
  - Some answers name the account id in the prose. That is allowed (the id comes from the tools, G2); every
    public file redacts it.

**D30-7. CI** (Zayyan's approval 2026-12-22, commit 34446cd): the test job installs the `tracking` and
`investigator` extras inside GitHub's runner, as pip installs only, so the MLflow, ONNX and investigator
tests run in CI. The torch check is kept, and a new step fails if any extra is missing, so these tests
cannot silently skip. CI has no Ollama and no model: the investigator tests use the scripted fake model.
Checked before the change: every pinned package has a Python 3.11 Linux wheel (PyPI metadata), the frozen
files hash the same in a fresh checkout (`.gitattributes` forces LF), and the 184 affected tests pass
locally with CI's environment markers set.

**D30-8. Open item: OLLAMA_NO_CLOUD.** Left unset, as Zayyan asked. The Ollama the project uses is Zayyan's
own install. The project cannot set the variable for the tray app (D26), and did not set it on the
`ollama serve` it started itself. Ollama listened on 127.0.0.1 only and the investigator calls only
http://127.0.0.1:11434 (G9). Whether Ollama's cloud features stay off is not checked by this project; this
is open for Zayyan.

**Next:** the held-out run, approved by Zayyan on 2026-12-22 (D31-1 below). No fallback model without Zayyan's yes.

**D31-1. The single held-out run** (Zayyan's approval 2026-12-22, 'yes'; validation-use row 37 committed first,
343d8ac; prompts v2, code 343d8ac, nothing uncommitted; G10 passed; this project started and then stopped its own
`ollama serve` on 127.0.0.1). 20 questions never used for tuning. Nothing was changed after reading the result.
Results: docs/results/investigator_heldout.csv (ids redacted) and investigator_heldout_summary.json (the
script's printed summary, saved as printed).

*(Corrected 2026-12-22: 16 of 20. H16 was a false pass.)*

**Result: 17 of 20 pass (85%).** 16 of 16 routing forms valid, 15 answers, 5 refusals, 0 blocked, 2 rewrites.
All 5 refusals and all 3 list questions pass. All 3 failures are questions about tree v2's reasons:
- **H13 and H14 (wrong role).** Asked for the top reason, the answer named a column that is a real fact in the
  tool output but not the strongest one (H13 ach_out, expected max_usd_ach; H14 max_usd_ach, expected
  ach_share). The checker passed both: this is exactly the limit recorded on Day 28 (D28-2), numbers and names
  are matched against all facts, not their role. Seen on the held-out half for the first time on a column name.
- **H15 (false "not stated").** The answer said the column "is not explicitly stated in the provided facts",
  although the facts held it. No number was wrong, so the checker let it through after one rewrite. The scorer
  correctly failed it. *(Corrected 2026-12-22: this explanation was wrong. The model had picked the `score`
  tool, which returns no reasons, so the facts really did not hold the column. The mistake was the choice of
  tool. H16 made the same mistake. So all 16 forms were valid, but only 10 of the 12 fact questions got the
  right tool.)*

**D31-2. Reading it honestly.** Tuning ended at 20 of 20 after changes made with the answers in view; the
held-out 17 of 20 is the number to quote, and it is lower, as expected. With 20 questions one question is 5
percentage points *(corrected: 16 of 20; a Wilson 95% range is about 58% to 92%)*, so the difference between 17 and 20, and any range around 85%, is wide: no interval was
computed and none is claimed. The weak spot is specific (reason questions), not general: the other 17 pass.
Evaluated on a public synthetic benchmark's validation days, with questions written by this project; it
says nothing about other questions or real banks.

**D31-3. Not done, on purpose.** No prompt, code or scoring change after this read, and no second held-out run:
the half is spent. Fallback rule: it never takes held-out results as a reason, so no fallback question arises.
Possible work for later, not started and not tuned on this half: have code (not the model) name the strongest
reason, the way it already writes lists, which would remove the H13/H14 wrong-role failures by construction. That
is a design change for Zayyan to decide; any new evaluation would need new questions.
