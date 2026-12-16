# The first features (Day 6)

Decided by Zayyan on 2026-12-17. Code: src/mulewatch/features.py and src/mulewatch/sql/features_account_day.sql. Build: `scripts/build_features.py`. Numbers below are measured on TRAIN days Sep 3-6 unless stated. No model has been trained.

## What a feature is

A model can't read a list of transfers. A feature is one number that sums up what an account did, such as "how many different accounts did it deal with today?" There are 30, and one row per active account per day.

## The rules every feature follows

1. **Only today and the 2 days before.** The row for Sep 5 uses transfers from Sep 3, 4 and 5. Deleting every later transfer changes nothing (tests/test_features.py).
2. **Only one thing is learned from data:** what each currency is worth in US dollars. It is learned from TRAIN transfers and saved in [feature_manifest.json](feature_manifest.json). Validation uses the saved rates.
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

## Zero and empty are different

"Sent 0 transfers" is a fact, so it is 0. "Largest amount sent" has no answer for an account that sent nothing, so it is empty. `max_match` is empty for 73.7% of rows, because most accounts don't both send and receive on the same day. Tree models accept empty values; for the GNN we fill them and add a yes/no flag on Day 12.

## Sep 1 and 2

Those days don't have 2 days before them, so their history is empty and models don't learn from them. That leaves 743,890 rows and 2,843 positives (1,160 positives are not used). Their transfers still count as history for Sep 3 and 4. The saved split is unchanged, and `load_features("train")` gives both models the same rows.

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

- **How fast money moves on.** That is Day 7.
- **The network beyond direct partners.** That is Day 8.
- **Slow behaviour.** Nothing older than 2 days is seen. A "new" partner may be an old one from last week.
- **Weekends.** On Monday Sep 5 the 2 days before are a quiet weekend, so 62% of partners look new on average, against 11-20% on the other days learned from. `new_partners` alone scores 0.012 that Monday and 0.027-0.035 on the other days. Validation (Wednesday and Thursday) is not affected. How a model copes is not measured.
- **Hubs.** The 15 hubs get very large counts. Results are still shown with and without them.
- **Real banks.** ACH, paying oneself and the rest are patterns of a public synthetic benchmark.
