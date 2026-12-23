# Investigator v2

Written 2026-12-23. Code: `src/mulewatch/investigator/v2.py`. Tests: `tests/test_investigator_v2.py`. Evaluated on a public synthetic benchmark; Sep 3-8 only; no labels, no database, this computer only.

## Why a second version
In v1 (16 of 20 held-out questions right) a small language model chose the tool **and** wrote the answer. Two of its four mistakes named a real but wrong column, and two used the wrong tool. Numbers and names are exact work, so in v2 code does all of it.

| Step | v1 | v2 |
|---|---|---|
| Question to request (tool, day, place or K) | model | model **or** plain keyword rules |
| Check the request against the question's own days and numbers | - | code |
| Write the answer | model, checked by code | code |
| Unclear question ("why was it flagged?") | often answered | says what is missing |

If a router gets a day or number wrong, the answer is a refusal, not a wrong answer. A wrong **tool** can still give a true answer to another question; the first line of every answer says which account and day it is about.

## How it is measured
Only the request is graded, because everything after it is code. 40 development questions and 60 held-out questions were frozen before any router was written (`docs/investigator_v2_questions.txt`). Claude wrote both the questions and the rules, so these numbers are likely too good. **The real test needs at least 20 questions from someone else.**

**Correction, 2026-12-24:** this page, TASKS.md, DECISIONS.md and the frozen questions file said that Zayyan writes those 20 questions. They were written by a separate Claude chat at Zayyan's request, not by Zayyan. That chat had read investigator_v2.md, but not the question files or the code. The frozen file itself is not edited.

- Rounds on the development questions: `docs/results/investigator_v2_rounds.csv` (at most 3 per router). They were used to improve the rules, so they are not a result.
- Rule: if the model is not better than the keyword rules on the held-out questions, the keyword rules are used. They need no GPU and no download.

**State:** the keyword rules are used (development: 38, then 40 of 40). The model router (granite4:3b, local) was measured once on the same questions on 2026-12-23: **33 of 40**. It refused 2 clear questions, chose the wrong tool for 1, answered 3 it should have refused (such as "who is behind this account?"), and refused 1 for the wrong reason. Compare it with the keyword rules' first round (38), because their 40 came after tuning on these questions. The plan says to use the simpler router unless the model is better, so the model is off. The held-out questions have not been used; they decide, once.

## Wrong-account questions (added 2026-12-23, after round 3)
About 8,000 random questions, also with a router that returns random forms, showed that some answers were about the wrong account: "account 17" was read as place 17, "twenty-first" as 1, "-4" as 4, "2.5" as 2, "Sep 3-8" as Sep 3, "the top 5" as place 5, and "the top account ... with place 9" ignored one of the two. `settle()` now runs a form only if the question itself names exactly that day and that one account or list length; everything else gets the "unclear" answer. It applies to every router, so the language model cannot do it either. An account's own number is never accepted as a place.

The keyword router had used its 3 development rounds, so this version was **not** scored on the 40 development questions. On 18 new clear questions it got 15 right at first. "The first 30 accounts" was refused (fixed, now 16). "Account #1" is still refused, because it could mean an account number. "The story behind the account ranked 12th" gets scores instead of reasons (the router, left as it is). The held-out questions are still unused and will show whether it became too strict.
