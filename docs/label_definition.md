# Label definition (Day 3)

Decided by Zayyan on 2026-12-16. Code: `src/mulewatch/labels.py` and `src/mulewatch/sql/labels_*.sql`. Build it with `scripts/build_labels.py`. All counts below were measured on HI-Small using all 18 days. They are for understanding only, not for choosing a model.

## What we predict

**Main task (accounts):** each day, for every account that was active that day, "was this account involved in laundering today?"

**Secondary task (transactions):** for every transaction, "is it laundering?" This is the raw `is_laundering` flag. **Changed on Day 12 (Zayyan, option 1a):** the GNN scores account nodes directly, on the same account-day labels as the tree (docs/graph_definition.md). Classifying transactions and rolling them up to accounts is kept as a possible Day 16 ablation. Published AMLworld results classify transactions, so they are not directly comparable with MuleWatch's account-day results.

We say "involved in laundering", not "mule". A mule receives money and passes it on. Our label also counts accounts that only send or only receive laundering money.

## The rules

1. **Account key = (bank, account id).** 515,088 accounts. 8 account ids appear under two banks; they stay two accounts. (Using the id alone would give 515,080 accounts and the same positives.)
2. **Active on day D** = the account sent or received at least one transaction on calendar day D (midnight to midnight, timestamps as in the file).
3. **Label on day D = 1** if any transaction that account sent or received on day D is laundering, else 0. Sending and receiving both count.
4. **The label only looks at day D.** Features for day D may use transactions up to the end of day D. Nothing after day D is used, so a later day can never change an earlier label (`tests/test_labels.py` deletes all later rows and checks this).
5. **The 9 surplus duplicate rows are kept** (all label 0).
6. **Unlisted laundering rows stay laundering.** 1,968 laundering rows are in no listed pattern; they count for the label and are tagged `UNLISTED`.
7. **Hubs stay labelled.** The 15 accounts at bank 070 are tagged `is_hub`; results are reported with and without them.

## Timeline

```
            Sep 1 ... Sep 4 |   Sep 5   | t |   Sep 6   | Sep 7 ...
features    [==== everything up to t ===]
label                        [= Sep 5 =]       (touched laundering on Sep 5?)
```

`t` is midnight at the end of day D. The label for Sep 5 is known at `t`; it never uses Sep 6 or later.

## Files (written to `data/labels/`, not committed)

| File | One row per | Columns |
|---|---|---|
| `accounts.parquet` | account (515,088) | `node_id` (0..N-1, by first appearance), `account_key`, `bank`, `account`, `is_hub` |
| `account_day_labels.parquet` | active account-day (2,480,285) | `node_id`, `day`, `label`, `sent_laundering`, `received_laundering`, `pass_through`, `touches_listed`, `touches_unlisted`, `only_via_hub` |
| `transaction_labels.parquet` | transaction (5,078,345) | `row_id`, `ts`, `from_node`, `to_node`, `label`, `typology` |

Both models load these same files (CLAUDE.md rule 13). `node_id` is numbered by first appearance, so deleting later rows never renumbers an earlier account.

**Reporting-only columns, never features:** `is_hub`, `typology`, `sent_laundering`, `received_laundering`, `pass_through`, `touches_listed`, `touches_unlisted`, `only_via_hub`. They are built from the laundering flag. `label` is the target.

## Measured numbers (all 18 days)

- 8,053 positive account-days out of 2,480,285 (0.325%); 6,357 distinct positive accounts.
- Positives: 3,965 involve sending, 4,463 receiving, 333 are `pass_through` (received laundering, then sent laundering later the same day). 4,648 touch a listed pattern, 3,406 touch unlisted rows.
- 633 positive account-days exist only because the account received laundering money from a hub (`only_via_hub`).
- On Sep 1 to 10 there are 504 to 860 positive accounts per day. With an alert budget of 100 accounts a day, even a perfect ranking finds at most about 12% to 20% of them.

## What this label does NOT capture

- It is not proof of a mule. It includes accounts that only send or only receive.
- It is a same-day label: the alert comes after the day's transactions exist. It is not an early warning. A next-day forecast was considered and not chosen.
- The labels come from the simulator, not from investigators.
- 3,187 positive accounts (about half) are positive only through unlisted rows, whose shape we do not know.
- A laundering attempt usually runs longer than a day (305 of 370 attempts cross midnight), so a time split will cut through attempts.
- The last 8 days (Sep 11 to 18) are sparse: 922 of the 923 active account-days there are positive (715 of the 716 distinct accounts), so ranking active accounts on those days is not meaningful. Day 4 must write a rule for them.
- `pass_through` only sees the same day.
