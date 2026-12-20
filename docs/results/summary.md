# Results summary (validation, Sep 7-8)

Generated from docs/results/results.csv by scripts/summarise_results.py; do not edit by hand. Evaluated on a public synthetic benchmark (IBM AMLworld HI-Small), validation days only; the test days are locked until Day 18. PR-AUC is pooled over both days with its 95% range (200 bootstrap draws over accounts); "new accounts" leaves out every account positive on Sep 3-6. F1 uses a cut-off chosen on these same days, so it is slightly flattering. Floor rules and the hubs-first diagnostic are from Day 5; the tree and its ablations from Days 9-10; the GNN from Day 15 (docs/gnn_definition.md).

| run | kind | PR-AUC | no hubs | new accounts | F1 | precision at 100 | recall at 100 / ceiling |
|---|---|---|---|---|---|---|---|
| random | floor | 0.0036 (0.0034-0.0038) | 0.0036 | - | 0.007 | 0.004 | 0.0% / 12.3% |
| transfers today | floor | 0.0243 (0.0152-0.0349) | 0.0062 | - | 0.044 | 0.165 | 2.0% / 12.3% |
| counterparties today | floor | 0.0270 (0.0176-0.0389) | 0.0083 | - | 0.052 | 0.178 | 2.2% / 12.3% |
| ACH share | floor | 0.0233 (0.0214-0.0253) | 0.0237 | - | 0.067 | 0.032 | 0.4% / 12.3% |
| ACH count | floor | 0.0251 (0.0223-0.0291) | 0.0255 | - | 0.078 | 0.045 | 0.6% / 12.3% |
| hubs first | diagnostic | 0.0185 (0.0103-0.0273) | 0.0036 | - | 0.033 | 0.138 | 1.7% / 12.3% |
| tree 15/200 (all 40) | model | 0.3929 (0.3685-0.4154) | 0.3995 | 0.3116 | 0.437 | 0.900 | 11.0% / 12.3% |
| gnn h64-l2-mean-lr0.001 (sampled, budget 25) | model | 0.5358 (0.5133-0.5619) | 0.5441 | 0.4685 | 0.560 | 1.000 | 12.3% / 12.3% |
| tree v2 l2=0 hess=0.001 step=1 lr=0.1 | model | 0.4543 (0.4307-0.4777) | 0.4619 | 0.3839 | 0.474 | 1.000 | 12.3% / 12.3% |
| tree ablation A all 40 | ablation | 0.3929 (0.3685-0.4154) | 0.3995 | 0.3116 | 0.437 | 0.900 | 11.0% / 12.3% |
| tree ablation B without Day 8 | ablation | 0.4200 (0.3959-0.4457) | 0.4270 | 0.3434 | 0.444 | 0.990 | 12.2% / 12.3% |
| tree ablation D Day 6 only | ablation | 0.4166 (0.3896-0.4428) | 0.4235 | 0.3441 | 0.438 | 0.990 | 12.2% / 12.3% |
| tree ablation E without Day 7 | ablation | 0.3556 (0.3292-0.3883) | 0.3615 | 0.2763 | 0.438 | 0.820 | 10.1% / 12.3% |
| tree ablation F without money columns | ablation | 0.3246 (0.2985-0.3501) | 0.3301 | 0.2402 | 0.349 | 0.935 | 11.5% / 12.3% |
| tree ablation C without in_partners_3d | ablation | 0.4022 (0.3762-0.4264) | 0.4089 | 0.3280 | 0.427 | 0.965 | 11.8% / 12.3% |
| tree ablation G without ACH columns | ablation | 0.2915 (0.2651-0.3181) | 0.2964 | 0.2225 | 0.383 | 0.770 | 9.5% / 12.3% |
