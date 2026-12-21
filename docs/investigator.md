# The investigator (Days 26-31)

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

Tests: tests/test_investigator_tools.py, 35 tests on the Day 21 toy store, plus one on the real saved
store, local only (validation-use row 36, a reporting read). Thirteen bugs were planted, one at a time.
The first run caught 12. The missed one, a route's own day refusal losing its text, had no test of its
own, because the tool layer's check always answered first. A test now feeds a refusal straight from the
route. Rerun: 13 of 13.

**D27-7. Days 27 and 28 get explainer sections, not notebooks,** as the approved plan lists them. Their
numbers are checked in notebook 26 (Day 29), which runs the tools, the checker and the wiring together.
