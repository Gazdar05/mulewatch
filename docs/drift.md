# Day 24: the in-house drift check (PSI and KS)

Written 2026-12-22. Evaluated on a public synthetic benchmark (IBM AMLworld HI-Small). Reporting only:
no model was retrained, no feature dropped or changed, no threshold moved, no label read. Test and
stress stay closed (the unlock log still has exactly 2 lines).

**Drift** means the inputs a model sees later look different from the inputs it learned from. Here the
reference is the training days the models learned from (Sep 3-6), and the comparison is the validation
days (Sep 7-8). Later days are not used: they are closed.

## Decisions and reasons

**D24-1. Written in-house, no new package.** PSI and KS fit in about 60 lines of numpy
(src/mulewatch/drift.py), so every step is readable and tested. The KS statistic is checked against
SciPy's `ks_2samp` (already installed) on data with ties. Evidently was not installed (decided 2026-12-21).

**D24-2. The rule was committed before any drift number** (docs/drift_rule.json, then validation-use
row 34, then the read). It fixes the columns, the days, the bins, the smoothing, the labels and two
self-checks.

**D24-3. PSI bins come from the training days only.** Cut points are the 10th to 90th percentiles of the
reference's non-empty values, with duplicates removed, so a column that is mostly 0 gets fewer bins. Empty
values get their own bin, because a change in how often a column is empty is drift too. The same cut
points are applied unchanged to every comparison. Each bin's share is raised to at least 0.0001 before
the log, so an empty bin cannot give infinity.

**D24-4. KS reports the size D, not a p-value.** With hundreds of thousands of rows on each side, almost
any difference has a tiny p-value. D, the largest gap between the two cumulative distributions, is a
size. Empty values are left out of KS and counted separately.

**D24-5. The labels are conventions, written down first.** PSI: small below 0.10, moderate 0.10 to 0.25,
large above 0.25, the usual rule of thumb from credit scoring. KS: notable above 0.10, chosen for this
project. Neither is a measured result of this project.

**D24-6. No scheduler.** There are no new days to monitor: every later day is closed. The check is a
re-runnable script, `python scripts/drift_check.py`, which refuses unless the rule is committed and
unchanged, its log row exists and the unlock log holds its 2 lines.

**D24-7. The per-day diagnosis was added after the result.** It was logged first (validation-use row
35) and does not change the rule or any label.

## Self-checks (before anything was reported)

The training days against themselves give PSI 0 and D 0 on all 40 columns. A planted copy of the
validation rows with `out_count` shifted by one training standard deviation gets PSI 9.11 (large) and D
0.9999 (notable). Both pass, so the check can see drift when it is there.

## Result: the drift is not small

Sep 3-6 (743,890 account-days) against Sep 7-8 (450,244):

| Label | Columns |
|---|---|
| PSI small | 34 of 40 |
| PSI moderate | 3: `prev_partners` 0.185, `prev_ach_count` 0.220, `match_gap_minutes` 0.113 |
| PSI large | 3: `new_partners` 0.338, `prev_in_count` 0.322, `new_partner_share` 0.294 |
| KS notable | 6: `new_partner_share` D 0.224, `new_partners` 0.215, `match_gap_minutes` 0.198, `prev_in_count` 0.188, `in_partners_3d` 0.144, `prev_usd_in` 0.101 |

Every flagged column describes the past: the 2 days before (`prev_*`), partners not seen in them
(`new_*`), or the 3-day window (`match_gap_minutes`, `in_partners_3d`). None of today's own counts or
amounts is flagged. Sep 7 and Sep 8 alone give the same picture (the largest PSI is `new_partners`
on both, 0.338).

The two frozen models' saved scores barely move: PSI 0.058 for the GNN and 0.013 for tree v2, both small.
Sep 3-6 scores are IN-SAMPLE (the models were fitted on those days), so this is reported only.

## Why: the calendar

Sep 3 and 4 2022 were a Saturday and a Sunday, with fewer active accounts: 147,077 and 147,157
account-days, against about 225,000 on each weekday. Each training day was compared alone with Sep 7-8
(docs/results/drift_by_day.csv). In the table, flagged = the 8 columns flagged in the main view (PSI moderate or large, or KS notable).

| Training day | Weekend days in its look-back (D-2, D-1) | Mean PSI, flagged columns | Mean PSI, the other columns | Columns moderate or large |
|---|---|---|---|---|
| Sat Sep 3 | 0 | 0.454 | 0.130 | 23 |
| Sun Sep 4 | 1 | 0.320 | 0.114 | 19 |
| Mon Sep 5 | 2 | 0.835 | 0.015 | 8 |
| Tue Sep 6 | 1 | 0.112 | 0.008 | 3 |

Validation days look back over no weekend day. Two patterns show:
- **The weekend days themselves differ on many columns** (19 to 23 moderate or large), today's counts
  included. Pooled with the weekdays, most of that averages out.
- **The day after a weekend differs on the history columns only.** Monday Sep 5 has the whole weekend
  in its look-back and the largest history drift (`new_partners` PSI 2.11), while its other columns are
  close to validation (mean PSI 0.015). Tuesday Sep 6 has only Sunday in its look-back and drifts on 3
  columns (`prev_in_count` 0.518, `prev_ach_count` 0.341, `prev_out_count` 0.253).

So the drift found here follows the weekly calendar: Sep 3-6 hold a weekend and the Monday after, and
Sep 7-8 are mid-week. This is **consistent with** a calendar effect, not proof of one. Six days cannot
separate a weekly pattern from a slow trend, and no later day may be read to settle it.

## What it means and what changes

Nothing changes: the models, features, cut-offs and scores stay frozen. Three points for later reading:
- **Validation numbers come from mid-week days only.** The models learned from a mix that includes a
  weekend; validation never tested a weekend.
- **History columns carry the calendar.** On a day after a weekend, `prev_*` and `new_*` are lower or
  higher for reasons that have nothing to do with laundering.
- **The model scores moved far less than the inputs.** On this pair of windows, that much is measured.

## Tests and planted bugs

tests/test_drift.py, 14 tests on toy data. 11 bugs were planted one at a time, all caught: smoothing
removed, bins closed on the wrong side, the empty bin dropped, KS ties counted wrongly, KS keeping empty
values, the large label at 0.25 inclusive, cut points fitted on the compared side, cut points from the
0th to the 100th percentile, the PSI sign flipped, a rule edit not flagged, the compared side's empty
share computed from the reference.

## Added 2026-12-24: alert counts and scores, Fridays only with Fridays

The input check missed the problem that hurt most: on Friday Sep 9 most inputs looked close to normal, yet only 28% of the alerts were right, against 66% to 68% at the weekend. So `drift.alert_table` also gives, for each day and without any label: active accounts, alerts by budget, accounts over the fixed cut-off, and how far the scores moved.

- A day is compared with the same weekday a week before. If there is none, with the latest earlier day of the same kind (Friday, other working day, weekend). If there is none, it says "no fair earlier day" instead of a misleading number.
- On HI-Medium Sep 9-11 ([file](results/hi_medium_alert_drift.csv)) only Sunday has a fair partner, Saturday: scores moved little. HI-Medium has no second Friday that may be used, so the Friday comparison starts to work on HI-Large's full weeks.
- **It does not measure quality.** Without labels it can only say "this day is unusual, look closer". Reporting only: nothing changes because of it.
