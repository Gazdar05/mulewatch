# Open work (release 2)

Finished work is in [history/TASKS_release1.md](history/TASKS_release1.md) and [DECISIONS.md](DECISIONS.md).

| Step | What | State |
|---|---|---|
| 0 | Tag `release-1` | done 2026-12-22 |
| 1 | Shorter rules, history moved | done 2026-12-22 |
| 2 | Correct the public record, then one push | done 2026-12-22: 458ec2b and the tag pushed, CI green |
| 3 | Better measuring on HI-Small: learn on earlier days, check on Sep 5, 6, 7, 8 (development only) | done 2026-12-22 |
| 4 | Repair the tree | done 2026-12-22, [results](release2_dev.md) |
| 5 | Add partner columns | done 2026-12-22, [results](release2_dev.md) |
| 6 | The GNN on the same days with the same number of settings | done 2026-12-22, [results](release2_dev.md) |
| 7 | One clean final test on HI-Medium | [recipe](hi_medium_recipe.md) frozen, all models trained and frozen, test run rehearsed 2026-12-23. Ready, but the test days still need a separate yes: [opening checklist](hi_medium_opening_checklist.md) |
| 8 | Publish release 2 | waits for 7; [model card v3](model_card_v3.md) is drafted with the test numbers pending |
| 9 | Investigator v2: code writes every number and reason | [built](investigator_v2.md) 2026-12-23; the held-out questions are unused and need at least 20 written by Zayyan |
| 10 | Small static demo | the export works locally; the public file is refused because some cases could be linked back to one account. Decided 2026-12-23: a public demo shows real totals and made-up accounts only; not built yet |

Open question: `OLLAMA_NO_CLOUD` is left unset (Zayyan's choice, docs/investigator.md D30-8).
