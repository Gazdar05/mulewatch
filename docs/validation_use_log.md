# Validation use log (Day 10 onwards)

Every read of the validation days (Sep 7-8) is listed here, with its purpose. Validation scores never choose features, settings or the cut-off after Day 9; the Day 9 reads are recorded in docs/model_definition.md (4 tries, the final model, ablations A-F).

| # | Date | Stage | What was read | Purpose | Changed anything? |
|---|---|---|---|---|---|
| 1 | 2026-12-18 | Day 10 Stage A | Validation features, truth and pattern types; the saved model's scores and gain | Per-pattern share found at 100 a day, and what the tree relies on, for the plan | No |
| 2 | 2026-12-18 | Day 10 Stage A | The same scores | Share of listed and unlisted positives found at 100 to 5,000 alerts a day, for the plan | No |
| 3 | 2026-12-18 | Day 10 Stage B | Validation features and truth, with a model fitted on Sep 3-6 without the 5 ACH columns (`evaluate_tree.py ach`) | Ablation G, reporting only (results.csv, ablations.csv) | No |
| 4 | 2026-12-18 | Day 10 Stage B | Validation features (Sep 7 and Sep 8), with the frozen model (`evaluate_tree.py importance --day`) | Per-row contributions on validation, reporting only (importance.csv) | No |
| 5 | 2026-12-18 | Day 10 Stage B | Validation features, truth, pattern types and payment formats, with the frozen model's raw scores (`evaluate_tree.py breakdown`) | Breakdowns and the budget curve (pattern_breakdown.csv, format_breakdown.csv, budget_curve.csv) | No |
| 6 | 2026-12-18 | Day 11 check | Validation features, with the saved model and with a fresh refit of the same setting (leaves 15, min leaf 200, 922 rounds, Sep 3-6) | Reproducibility under the new environment: score checksum d65446dda0dcf5f5 reproduced both ways | No |
| 7 | 2026-12-18 | Day 12 | Validation transfers (965,524; ids, minutes, dollars, payment format, self-transfer) built into `data/graph/edges_validation.parquet`; the Sep 7 and Sep 8 windows counted and checked against the cut-off | Building the GNN's validation inputs. **No validation label, laundering flag or tag was read** | No |
| 8 | 2026-12-18 | Explainer (approved by Zayyan, option 2B) | Validation features, truth and hub tags, with the frozen model's raw scores (`scripts/build_explainer_curve.py`) | Totals only for the explainer: precision and recall at 1,080 budget points (`explainer_curve.csv`) and the precision-recall curve (`explainer_pr.csv`); checked against `budget_curve.csv` and the recorded PR-AUC 0.3929 | No |

Apart from the reproducibility check above (row 6), Day 11 read validation 0 times. From Day 17b on, every validation try of tree v2 and of the GNN is one row here (budget: 8 each, docs/model_plan_v2.json); the rows above are reporting reads, not tries.
