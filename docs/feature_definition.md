# The features (Day 6: 30, Day 7: 6 more)

Day 6 decided by Zayyan on 2026-12-17, Day 7 approved by Zayyan on 2026-12-17 (options 1D, 2B, 3A, 4B, 5A, 6B). Code: src/mulewatch/features.py and src/mulewatch/sql/features_account_day.sql. Build: `scripts/build_features.py`. Numbers below are measured on TRAIN days Sep 3-6 unless stated. No model has been trained.

## What a feature is

A model can't read a list of transfers. A feature is one number that sums up what an account did, such as "how many different accounts did it deal with today?" There are 36 (30 from Day 6, 6 from Day 7), and one row per active account per day.

## The rules every feature follows

1. **Only today and the 2 days before.** The row for Sep 5 uses transfers from Sep 3, 4 and 5. Deleting every later transfer changes nothing (tests/test_features.py).
2. **Only two things are learned from data**, both from TRAIN transfers and saved: what each currency is worth in US dollars, and how many accounts each bank has (Day 7, see below). Validation uses the saved values unchanged. The rates and the bank-size summary are in [feature_manifest.json](feature_manifest.json).
3. **Never inputs:** date, account id, bank id, `node_id`, the hub tag, pattern type, labels and every other reporting column. The code accepts only the approved list. `node_id` and `day` are in the file for joining only.
4. **Test and stress features don't exist yet.** They are built on Day 18, under the logged unlock.

## The features

"Partner" means another account. A transfer to oneself counts in `self_count` and the payment types, and nowhere else.

| Feature | Meaning | Why it might help | Uses |
|---|---|---|---|
| `out_count`, `in_count` | Transfers sent, received | Mules move money through quickly | Day D |
| `self_count` | Transfers to itself | See "What stands out" | Day D |
| `partners`, `out_partners`, `in_partners` | Different accounts dealt with: all, paid, paid by | Many payers is a fan-in; many payees is a fan-out | Day D |
| `partner_banks` | Different banks those partners use | Laundering tends to cross banks | Day D |
| `ach_out`, `ach_in`, `ach_share` | ACH transfers sent (including to itself) and received; ACH as a share of all | ACH is the riskiest payment type in TRAIN | Day D |
| `cheque_count`, `credit_card_count`, `cash_count`, `wire_count`, `bitcoin_count` | Transfers of each other type | Many cheques or card payments look like ordinary life | Day D |
| `usd_out`, `usd_in` | Total dollars sent, received | Size of the flow | Day D, TRAIN rates |
| `max_usd_out`, `max_usd_in`, `max_usd_ach` | Largest transfer sent, received, and by ACH | One big movement stands out | Day D, TRAIN rates |
| `max_match` | Largest in against largest out: smaller ÷ larger. 1 means equal | Passing on nearly the same amount | Day D, TRAIN rates |
| `total_match` | The same for the day's totals | Money in is about money out | Day D, TRAIN rates |
| `prev_out_count`, `prev_in_count`, `prev_partners`, `prev_ach_count` | The same counts for the 2 days before, partners only | Is today unusual for this account? | D-2, D-1 |
| `prev_usd_out`, `prev_usd_in` | Dollars in the 2 days before | The same question, for money | D-2, D-1, TRAIN rates |
| `new_partners`, `new_partner_share` | Partners today not seen in the 2 days before; as a share of today's partners | New relationships can be a warning sign | D-2 to D |

## Day 7: speed, bursts and bank size (6 more features)

A **receipt** is a transfer an account received from another account; a **send** is one it sent to another account. Transfers to oneself are neither. "Later" always means a **later minute**: the file's times are whole minutes, and a receipt and a send in the same minute never count as a pair.

| Feature | Meaning | Why it might help | Uses |
|---|---|---|---|
| `best_match_today` | Take every receipt of day D and every later send of day D. For each pair divide the smaller amount by the larger (in dollars). Keep the highest. 1 means identical amounts | A mule passes on nearly what it received | Day D, TRAIN rates |
| `best_match_3d` | The same, with receipts from D-2 to D and sends from day D only | Money can wait a day or two | D-2 to D, TRAIN rates |
| `match_gap_minutes` | Minutes between the receipt and the send of that best 3-day pair. If several pairs tie on the best match, the shortest gap | How fast it moved on | D-2 to D |
| `max_in_60min` | The most partner transfers (sent and received) inside any 60 minutes of day D | Bursts of activity | Day D |
| `median_gap_minutes` | Sort the day's partner transfers by minute; the median of the gaps between neighbours. Same-minute transfers give a gap of 0 | Steady or in bursts | Day D |
| `bank_size_bin` | The account's bank, by number of accounts: 1 = 1-9, 2 = 10-99, 3 = 100-999, 4 = 1,000 or more | Bank size instead of bank id | Saved TRAIN counting window |

**How the match works.** It is the best single pair, not a flow: a receipt is not "used up", so one receipt can be the best partner of several sends. Example: an account receives 1,000 at 09:00 and 50 at 10:00, then sends 700 at 09:30, 980 at 10:00 and 20 at 10:20. The best pair is 980 against 1,000 (0.98, 60 minutes later). The 50 received at 10:00 does not pair with the 980 sent at 10:00, because it is the same minute. Notebook 07 runs this example through the real code. This differs from first-in-first-out matching (oldest money leaves first), which scored close to guessing when it was tried in the Day 7 options (that measurement is not kept in the repo).

**The bank-size summary is a counting window, not training rows.** It counts the accounts of each bank in transfers before Sep 3 (Sep 1-2) only. Counting Sep 1-6 would let a Sep 3 row see Sep 4-6. All 30,528 banks already appear there: 25,606 are in bin 1, 3,817 in bin 2, 1,082 in bin 3 and 23 in bin 4. It is saved in `data/features/bank_sizes.parquet`, its fingerprint is in the manifest, and validation and test use it unchanged. A bank not seen in the window would get an empty value, never 0. Exact bank sizes are **not** used: 215 banks have a size no other bank has, and they hold 25.5% of all accounts, so an exact size would re-encode the bank id. Bank 070 (the 15 hubs) shares bin 2 with 3,816 other banks, so the bin does not point to the hubs.

**What is empty.** `best_match_today` and `best_match_3d` are empty when the account has no receipt before a send (83% and 66% of training rows); `match_gap_minutes` is empty with `best_match_3d`; both 3-day columns are also empty on Sep 1-2. `median_gap_minutes` is empty with fewer than 2 partner transfers (20%). `max_in_60min` is a count, so an account with only transfers to itself gets a true 0. Never 0 for "no answer".

### How well each does alone (PR-AUC, guessing = the base rate)

TRAIN Sep 3-6 is the data used to choose or drop features; nothing was dropped. Validation Sep 7-8 is reported only. "Listed" and "unlisted" keep the normal accounts and only the positives of that kind, without hubs. Scores are high value first; low value first was no better than 0.0053 for any of them.

| Feature | TRAIN all | no hubs | listed | unlisted | Validation all | no hubs | listed | unlisted |
|---|---|---|---|---|---|---|---|---|
| *guessing (base rate)* | *0.0038* | *0.0038* | *0.0020* | *0.0018* | *0.0036* | *0.0036* | *0.0022* | *0.0014* |
| `best_match_today` | 0.0094 | 0.0095 | 0.0126 | 0.0017 | 0.0121 | 0.0122 | 0.0157 | 0.0014 |
| `best_match_3d` | 0.0280 | 0.0244 | 0.0397 | 0.0017 | 0.0305 | 0.0309 | 0.0451 | 0.0015 |
| `match_gap_minutes` | 0.0043 | 0.0042 | 0.0026 | 0.0017 | 0.0052 | 0.0052 | 0.0043 | 0.0014 |
| `max_in_60min` | 0.0210 | 0.0071 | 0.0018 | 0.0089 | 0.0216 | 0.0051 | 0.0023 | 0.0047 |
| `median_gap_minutes` | 0.0051 | 0.0051 | 0.0033 | 0.0019 | 0.0053 | 0.0054 | 0.0036 | 0.0019 |
| `bank_size_bin` | 0.0039 | 0.0039 | 0.0022 | 0.0017 | 0.0038 | 0.0039 | 0.0026 | 0.0014 |

The full table, for all 36 features, is in [results/feature_scores.csv](results/feature_scores.csv). No feature and view is above the 0.10 alarm; the highest is `best_match_3d` on listed positives in validation, 0.0451.

**The matched-amount score with its 95% range** (validation, 200 re-draws of the accounts, as in Day 5): 0.0305 with hubs (0.0207-0.0387) and 0.0309 without hubs (0.0223-0.0398), against 0.0036 for guessing. **I tried several versions** (same day, 24 hours and 3 days; gaps; first-in-first-out and simple ratios) before settling on this one, so the TRAIN score of 0.0244 may look a little luckier than it is. The code never used validation to choose; the Stage A report did show the validation score before approval, and 1D was chosen on training scores. The validation score is slightly above the best Day 5 rule (0.0270 with hubs), with overlapping ranges. For context only, and not a model result: the Day 5 bar for a model was a minimum of 0.0270 with hubs and 0.0255 without, and "clearly better" meant above 0.0389 and 0.0290.

### Limits of the Day 7 features (written down on purpose)

- **`best_match_3d` scores about guessing on unlisted patterns:** 0.0017 against 0.0018 in TRAIN and 0.0015 against 0.0014 in validation. Unlisted positives are about half of all positives (1,306 of 2,800 in TRAIN without hubs). It ranks listed positives higher than chance, but it is still weak (PR-AUC 0.0397 in TRAIN and 0.0451 in validation, against 0.0020 and 0.0022 for guessing). At 100 alerts a day, three of the four Day 5 rules found no listed positive at all.
- **Matches of 99.9% or more are positive 10.8% of the time** (66 of 612 account-days, TRAIN Sep 3-6, no hubs), against 0.38% overall. Almost all the signal is in that band, and it is probably a habit of the simulator (GUESS). Real launderers need not be this tidy.
- **The Monday limit for 3-day features.** The 3 days before Monday Sep 5 include a quiet weekend. `best_match_3d` scores 0.0182 on that Monday and 0.0308 on Tuesday (no hubs); 5.3% of account-days have a match of 0.9 or more on Monday against 7.2% on Tuesday to Thursday. Saturday Sep 3 is also low (0.019) and Sunday is not (0.030), with one day of each, so no weekday pattern can be claimed. The same-day `best_match_today` does not look back (0.0075 on Monday, 0.0103 on Tuesday). Stress days from Sep 11 are nearly empty, so look-back features will be weak there, Monday Sep 12 included. The validation days are midweek.
- **`max_in_60min` mostly counts hubs and busy accounts.** The hubs average 127 transfers in their busiest hour, other accounts 2.3. Its score is 0.0210 with hubs and 0.0071 without. On unlisted positives it scores 0.0089 (about 5 times guessing); on listed ones 0.0018, which is guessing. It also tracks the number of transfers (rank correlation 0.85 with `out_count + in_count`, TRAIN Sep 3-6, no hubs).
- **Speed alone is weak.** `match_gap_minutes` (0.0042) and `median_gap_minutes` (0.0051) are barely above guessing. They may only help together with the others (Day 9).
- **Midnight.** Many transfers are stamped in the first half hour of each day. We did not add a special rule.
- **Not built, by decision:** hour of day (the time zone is unverified, so "business hours" could not be claimed), first-in-first-out matching, exact or log bank sizes, a weekday flag (it would be a date in disguise).

### Notes for the GNN (Phase 3)

- Give it the **same 4 bank bins** (as a category), the **burst features** (`max_in_60min`, `median_gap_minutes`) as account features, and **time differences** (minutes since the last receipt or send), not clock hours.
- The GNN does not accept empty values. On Day 12 empty values are filled with the TRAIN median plus a yes/no flag; trees keep them empty.
- It will have the same look-back problem on Mondays.

## Zero and empty are different

"Sent 0 transfers" is a fact, so it is 0. "Largest amount sent" has no answer for an account that sent nothing, so it is empty. `max_match` is empty for 73.7% of rows, because most accounts don't both send and receive on the same day. Tree models accept empty values; for the GNN we fill them and add a yes/no flag on Day 12.

## Sep 1 and 2

Those days don't have 2 days before them, so their history is empty (including `best_match_3d` and `match_gap_minutes`) and models don't learn from them. That leaves 743,890 rows and 2,843 positives (1,160 positives are not used). Their transfers still count as history for Sep 3 and 4. The saved split is unchanged, and `load_features("train")` gives both models the same rows.

## What stands out

Share of accounts for which each is true:

| | Positive | Normal |
|---|---|---|
| Used ACH today | 91.3% | 32.6% |
| Dealt with a new partner today | 90.7% | 37.2% |
| Paid itself today | 21.2% | 1.8% |
| Largest in and out within 10% of each other | 2.6% | 0.7% |

- **No feature is too good to be true.** The alarm is a PR-AUC above 0.10 for one feature alone. The strongest, `ach_share`, gets 0.0281 without hubs, where guessing gets 0.0038.
- **Paying oneself** is a surprise. Those transfers are almost never the laundering ones, yet they mark accounts that are positive more often. This may be a habit of the simulator (GUESS).

## What these features do NOT capture

- **First-in-first-out flows** (which money left first), exact timings of sends against receipts in the same minute, and hour of day. See the Day 7 limits.
- **The network beyond direct partners.** That is Day 8.
- **Slow behaviour.** Nothing older than 2 days is seen. A "new" partner may be an old one from last week.
- **Weekends.** On Monday Sep 5 the 2 days before are a quiet weekend, so 62% of partners look new on average, against 11-20% on the other days learned from. `new_partners` alone scores 0.012 that Monday and 0.027-0.035 on the other days. Validation (Wednesday and Thursday) is not affected. How a model copes is not measured.
- **Hubs.** The 15 hubs get very large counts. Results are still shown with and without them.
- **Real banks.** ACH, paying oneself and the rest are patterns of a public synthetic benchmark.
