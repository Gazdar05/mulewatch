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
