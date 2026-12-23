# Alerts grouped into cases (release 3, step B)

Written 2026-12-24, before the first measurement with this code. An exploration on Sep 9-11 came earlier (the plan), so the idea itself was not chosen blind.

**The idea in plain words.** Today the model gives a list of single accounts. If three accounts on the list paid each other this week, an investigator would open them as one case, not three.

| Word | Meaning |
|---|---|
| Alert | one of the 50 highest-scored accounts per 10,000 active accounts of the day |
| Link | one alert paid another alert, on the scored day or the 2 days before |
| Case | all alerts connected by links, directly or through other alerts |
| Lone alert | a case of one account |

**Rules**
- No label is used to make a case. The code refuses a table that has a label column.
- Hubs (accounts with more than 200 transfers a day) never link others and stay alone, or one of them would tie hundreds of strangers together.
- A partner that is not on the list does not link two alerts.
- Nothing later than the end of the scored day counts.

**What is measured, per day, then with 3 seeds:** alerts, cases, the largest case, how often grouped and lone alerts are right, named rings with at least one member on the list, and rings per 100 cases opened.

**The fair rival.** Leaving out lone alerts saves work, but lone alerts may simply have low scores. So the same number of *lowest-scored* alerts is left out instead, and the right alerts kept are compared.

**Drop it if** (from the approved plan)
- cases grow past about 100 accounts, or
- lone alerts turn out to matter. Fixed before measuring: leaving them out loses more right alerts than leaving out the same number of lowest scores, on 2 or more of the 3 days.
