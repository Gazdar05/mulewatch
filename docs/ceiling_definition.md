# How much is left to find? (release 3, step A)

Written 2026-12-24, before the matched comparison was run. Days: Sep 3-8 to learn, Sep 9-11 to check. Sep 12-16 are not used.

**The question in plain words.** The models miss most accounts whose laundering has *no named pattern*. Is there anything in the data that sets them apart, or do they simply look normal?

**How**
1. Take each missed account: a positive with no named pattern, not on the partner tree's list of 50 per 10,000.
2. Find up to 20 normal accounts of the same day and kind: same most used payment type, similar largest amount (half a power of ten), similar number of transfers.
3. Train a small tree model on such groups from Sep 3-8, with the 86 approved columns, and see whether it can tell them apart on Sep 9-11.
4. Two controls. With the labels shuffled it must be a coin flip. On accounts with a *named* pattern it must work well, or the method itself is broken.

**The number:** ROC-AUC, the chance that a missed account scores above a look-alike normal one. 0.5 is a coin flip.

| Result | Words |
|---|---|
| whole range below 0.60 | "looks normal": stop working on this group |
| whole range above 0.65 | "a usable difference": list the columns that help |
| anything else | "a weak difference" |

**What a user would notice** is also reported: if this special model got its own list of 50 per 10,000 accounts, how many of the missed accounts would be on it, and how many of its alerts would be right.
