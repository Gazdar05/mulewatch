# Open work (releases 2 and 3)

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
| 7 | One clean final test on HI-Medium | done 2026-12-24, opened once: [model card v3](model_card_v3.md) |
| 8 | Publish release 2 | done 2026-12-24: model card and README |
| 9 | Investigator v2: code writes every number and reason | done 2026-12-24: [held-out run](investigator_v2.md), 69 of 80, goal of 90% missed |
| 10 | Small static demo | the export works locally; the public file is refused because some cases could be linked back to one account. Decided 2026-12-23: a public demo shows real totals and made-up accounts only. Its data file exists since 2026-12-24 (`scripts/export_demo.py site`, local). No page is built; publishing needs a yes |

## Release 3
Rules: [HI-Large recipe](hi_large_recipe.md), [cases](cases_definition.md), [average and second look](blend_definition.md), [ceiling](ceiling_definition.md).

| Step | What | State |
|---|---|---|
| A | Ceiling check: can missed accounts be told apart at all? | done 2026-12-24: a real but unusable difference, [results](release3_setup.md) |
| B | Alerts grouped as cases | done 2026-12-24: kept for the partner tree only |
| C | Average of tree and GNN, then the second look | done 2026-12-24: average kept, second look dropped |
| D | Small fixes: service on the release 2 model, drift, demo file | done 2026-12-24: [service](service.md), [drift](drift.md), [memory growth](gnn_memory_growth.md), ONNX removed; the demo file is local and not published |
| E | HI-Large rules, committed before the download | done 2026-12-24 |
| F | Download HI-Large, check it, seal the labels | done 2026-12-24: [data card](data_card.md) |
| G | Develop on Aug 8 - Sep 18 | done 2026-12-25, [results](release3_dev.md): average of tree and GNN kept, no retraining, edge numbering not tried |
| H | Freeze, rehearse, open once | frozen and rehearsed 2026-12-25; **the opening waits for Zayyan's separate yes** |

Open question: `OLLAMA_NO_CLOUD` is left unset (Zayyan's choice, docs/investigator.md D30-8).
