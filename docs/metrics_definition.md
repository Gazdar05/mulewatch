# How MuleWatch is scored (the ruler) and the simple rules to beat (the floor)

Decided by Zayyan on 2026-12-16 (Day 5). Code: src/mulewatch/metrics.py and src/mulewatch/baselines.py. Every number below is from [docs/results/results.csv](results/results.csv), measured on **validation only** (Sep 7-8) by `scripts/run_baselines.py`. No model has been trained, and the test and stress days are still locked.

## What is being scored

Each scorer gives one number per account per day: higher means more suspicious. The truth is the Day 3 label: did this account send or receive a laundering transfer that day? Validation has 450,244 account-days, of which 1,629 are positive. That is 0.36%, or about 1 in 276. (The often quoted 0.10% is per transfer; this is per account per day.)

The simple rules, the tree model and the GNN all go through the same code, on the same rows.

## Why accuracy is useless here

A "detector" that calls everyone innocent is right 99.64% of the time and catches nobody. So accuracy is never reported.

## The metrics

| Metric | In plain words | Good to know |
|---|---|---|
| **PR-AUC** (headline) | Sort all accounts from most to least suspicious. Each time you reach a real positive, ask: what share of the accounts so far was positive? Average those shares | Perfect is 1. Random guessing gets the base rate, 0.0036. Both days are ranked together, and each day is also shown |
| **Minority F1** | Draw one line and flag everyone above it. F1 is high only if most flags are right (precision) and most positives are flagged (recall) | The line is chosen on validation and then frozen for the test. On validation itself F1 is therefore slightly flattering |
| **Precision at 100 a day** | Of the 100 accounts investigators check each day, how many were positive? | Also computed for 50 and 200 |
| **Recall at 100 a day** | Of all the day's positives, how many were among those 100? | Must be read next to its ceiling |
| **Ceiling** | The best recall that any scorer could reach with that many alerts | See below |

**Ties.** Many accounts get the same score from a simple rule. Tied accounts share the last places on the list equally, so "16.6 hits" is an average over every fair way to break the tie. Ties are never broken by account number, because that number says which account appeared first.

### New versus known accounts (added on Day 9)

A model can learn to recognise accounts it has seen as positive before, almost like an account id. So `metrics.evaluate(..., known=...)` can also report: **new accounts** (every row of an account that was positive in the model's learning days is removed and the list refilled, with and without hubs), and the share found among the **known** and the **new** positives. Without `known`, the output is exactly the Day 5 output.

### Breakdowns and longer lists (added on Day 10)

`src/mulewatch/report.py` reports any scorer by pattern type and by payment format of the laundering transfers (an account-day touching two types counts under both), and at budgets from 50 to 5,000 alerts a day, in every view (with and without hubs, each day, new and known accounts). Ranking uses the raw score where a model gives one, so very high scores cannot tie at exactly 1.0. Pattern type and payment format are read only after scoring, never by a model.

### How to read the ceiling

Sep 7 has 769 positives. With 100 alerts, even a perfect detector finds only 100 of them: 13.0%. On Sep 8 it is 100 of 860: 11.6%. So a recall of 12% at 100 alerts would be close to perfect, not poor. While a day has more than 100 positives, "share of the best possible" is the same number as precision at 100.

### The 95% range

We re-draw the accounts at random 200 times and score each draw; the middle 95% of the results is the range. Both days of an account are drawn together, because 214,811 of the 235,433 accounts are active on both days and are not two separate pieces of evidence. The range covers luck in which accounts we happened to see. It does not cover a change of days, and there are only two.

## The breakdowns

- **Each day.** Two days can behave differently.
- **Without hubs.** The 15 hub accounts are taken out and the list is refilled. If a score collapses, it came from naming the same 15 accounts every day.
- **Listed and unlisted; continuing and other.** Which kinds of positives were found? These report only the share found, because a false alarm does not belong to any group.
- **Stress days (Sep 11-18).** Only the share of positives flagged at the frozen F1 line. The code refuses to give PR-AUC or precision there, because almost every active account is positive. On several of those days fewer than 100 accounts are active, so a top-100 list would flag everyone.

## The simple rules (the floor)

Each rule looks only at what the account did that day. One fact is learned from data, from the training days only: ACH is the riskiest payment type (0.579% of ACH transfers in train are laundering; the next, Bitcoin, has 0.037%).

| Rule | PR-AUC (95% range) | PR-AUC without hubs | F1 | Found in 100 alerts, Sep 7 / Sep 8 |
|---|---|---|---|---|
| Random | 0.0036 | 0.0036 | 0.007 | 0.3 / 0.4 |
| Transfers today | 0.0243 (0.015-0.035) | 0.0062 | 0.044 | 17 / 16 |
| Counterparties today | **0.0270** (0.018-0.039) | 0.0083 | 0.052 | 19 / 16.6 |
| ACH share | 0.0233 (0.021-0.025) | 0.0237 | 0.067 | 3.0 / 3.5 |
| ACH count | 0.0251 (0.022-0.029) | **0.0255** (0.022-0.029) | 0.078 | 5 / 4 |
| *Hubs first (diagnostic)* | *0.0185 (0.010-0.027)* | *0.0036* | *0.033* | *15.3 / 12.3* |

"Hubs first" is not a rule to beat. It cheats on purpose, to show what naming the 15 hubs every day is worth.

### What the floor says

1. **The rules beat random, and are still weak.** The best PR-AUC is about 7 times random, on a scale where perfect is 1. The best list finds 19 and 16.6 positives in 100 alerts; a perfect one finds 100.
2. **"Busy account" rules mostly find the hubs.** Without the hubs their PR-AUC falls by 75% (transfers) and 69% (counterparties), and their hits in 100 alerts fall from 16-19 to 2-5 a day.
3. **ACH rules do not depend on the hubs**, but they lean on a habit of this simulator.
4. **No single rule wins clearly.** The ranges of the four rules overlap.
5. **At 100 alerts a day, three of the four rules find no listed pattern at all** (fan-out, cycle and so on). The exception, ACH share, has 9,221 accounts tied for first place on Sep 7, so its list is a lottery among them.

**The bar for a model (decided by Zayyan, 2026-12-16):** PR-AUC 0.0270 overall **and** 0.0255 without hubs. Beating only the first could just mean the model found the hubs. These numbers are the minimum, not the goal, because the floor is weak. "Beat" means clearly beating: outside the rules' 95% ranges (the best rule's upper ends are 0.0389 with hubs and 0.0290 without), and always shown as a share of the ceiling as well. Choosing the bar from validation numbers is fine; it is not a test result.

## What these results do NOT prove

- Nothing about a real bank. They are evaluated on a public synthetic benchmark.
- Nothing about the test days, which have not been scored.
- That ACH is risky in real life. It is how this simulator was set up to behave.
- Nothing against published results: our label, split and metric differ from the paper's.
- That small gaps between rules are real. There are two days, and the ranges overlap.
