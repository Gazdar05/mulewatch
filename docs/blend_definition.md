# The average and the second look (release 3, step C)

Written 2026-12-24, before this code was measured. An earlier exploration on Sep 9-11 is in the plan: average 0.645, second look about +0.03 on the tree and +0.01 on the average. That code was not kept, so the numbers here may differ. The saved script counts.

| Idea | In plain words | Exactly |
|---|---|---|
| 1. Average | Ask both models and take the middle | mean of the partner tree's 3 seeds and the GNN's 3 seeds, each kind counting half, on raw log-odds |
| 2. Second look | Look again at accounts whose partners look suspicious | own score + 0.5 x (highest partner's score - the day's middle score), never less than the own score |

**Rule 4 (Zayyan, 2026-12-24):** the second look is allowed only if the first model never trained on the day being scored. The code refuses anything else. Labels are refused too, and hubs give nothing to their partners.

**The weight 0.5 comes from the exploration.** It is not tuned further.

**Drop rules, from the approved plan**
- Average: dropped if it does not clearly beat the better single model, the GNN with 3 seeds averaged. "Clearly" is the frozen rule: range above 0 and at least 80% of days, here 3 of 3.
- Second look: dropped if it adds less than 0.005 to the average, or puts more false alerts next to big accounts. Fixed before measuring: "big" = among the 1% of accounts with the most transfers in the window; "more" = a higher number of false alerts among the partners of those accounts, on 2 or more of 3 days.

**A fair doubt.** The average uses 6 trained models and the single model 3. Some of the gain may come from averaging more models of any kind.
