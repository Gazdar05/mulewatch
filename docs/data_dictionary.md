# Data dictionary: HI-Small_Trans.csv

**Main place to read the results: [notebooks/02_eda_hi_small.ipynb](../notebooks/02_eda_hi_small.ipynb)** (charts, plain-language explanations, and a check that every quoted number matches the data). This file is the short reference.

Measured 2026-12-16 on the 5,078,345-row table `transactions` (see docs/day1_validation.md).
Queries: `src/mulewatch/sql/explore_*.sql` and `laundering_rows.sql`; runner: `scripts/explore_hi_small.py`.

Meaning labels: **CONFIRMED** = checked against the data in this repo. **GUESS** = plausible reading, not verified; do not rely on it. The paper's own field descriptions were not read for this document.

| Raw header | Table column | Type | Meaning | Examples / observed range | Notes |
|---|---|---|---|---|---|
| (none) | `row_id` | BIGINT | Position in the CSV, 0-based. Added by our loader. | 0 to 5,078,344 | The file is not time-sorted. Sort by `ts` (then `row_id`) explicitly. |
| Timestamp | `ts` | TIMESTAMP | Time of the transaction, minute resolution. | 2022-09-01 00:00 to 2022-09-18 16:18 | Format `yyyy/MM/dd HH:mm`. Time zone unknown (GUESS: none, simulated clock). Day 1 hour 0 holds 344,208 rows vs 33,509 average per other hour that day; 235,962 of them are Reinvestment. |
| From Bank | `from_bank` | VARCHAR | Bank id of the sender. **CONFIRMED** sender: in FAN-OUT pattern blocks there is exactly 1 sending account per block. | `010`, `03208`, `021174` | Keep as text: as numbers, the 30,528 bank ids would collapse to 30,470, merging different banks. All 30,528 banks send; 15,850 receive. |
| Account (1st) | `from_account` | VARCHAR | Sender account id (unique within a bank id, see notes). | 9 characters, upper-case hex (real values not shown in public files) | Hex-like text. |
| To Bank | `to_bank` | VARCHAR | Bank id of the receiver. **CONFIRMED** receiver: in FAN-IN blocks there is exactly 1 receiving account per block. | `010`, `001` | |
| Account (2nd) | `to_account` | VARCHAR | Receiver account id. | same form as `from_account` | The raw header names both account columns `Account`. |
| Amount Received | `amount_received` | DOUBLE | Amount credited, in `receiving_currency`. **CONFIRMED**: received/paid is a near-constant rate per currency pair (e.g. US Dollar to Euro: median 0.8534). Where both amounts are at least 1, all 69,321 cross-currency rows are within 0.5% of their pair's median. Below 1, rounding distorts the ratio (1,477 of 2,849 rows are off by more than 1%). | 0.000001 to 1.05e12 | Heavy right tail: 2,464 rows above 1e9 in `amount_paid`. Amounts are not comparable across currencies. |
| Receiving Currency | `receiving_currency` | VARCHAR | Currency of `amount_received`. | 15 values, e.g. US Dollar (1,879,341 rows), Euro, Bitcoin | |
| Amount Paid | `amount_paid` | DOUBLE | Amount debited, in `payment_currency`. | 0.000001 to 1.05e12 | Equals `amount_received` in all same-currency rows (0 mismatches). |
| Payment Currency | `payment_currency` | VARCHAR | Currency of `amount_paid`. | 15 values (same set) | 72,170 rows have different payment and receiving currency. |
| Payment Format | `payment_format` | VARCHAR | Channel of the payment. | Cheque 1,864,331; Credit Card 1,323,324; ACH 600,797; Cash 490,891; Reinvestment 481,056; Wire 171,855; Bitcoin 146,091 | All 481,056 Reinvestment rows are self-transfers (same bank and account both sides) and all fall on 2022-09-01. Meaning of "Reinvestment" beyond that is a GUESS. |
| Is Laundering | `is_laundering` | TINYINT | 1 if the transaction is flagged as laundering. | 0: 5,073,168; 1: 5,177 (0.1019%) | Transaction-level flag. **CONFIRMED**: every one of the 3,209 patterns-file lines matches a row with label 1. The other 1,968 laundering rows (38%) are in no listed attempt: 1,275 ACH, 324 Cheque, 206 Credit Card, 108 Cash, 55 Bitcoin. Why they are unlisted is unknown. |

## Accounts
There is no account table in what we downloaded (the HI-Small accounts file was not fetched). An account key is (bank, account id).
- 515,080 distinct account ids; 515,088 distinct (bank, account) pairs. 8 account ids appear under two bank ids (4 pairs of bank ids, e.g. `0027755` and `0028248`, each shared by two accounts). Decided on Day 3 (2026-12-16): the account key is (bank, account id); the difference is negligible in size.
- Roles by (bank, account): 94,448 only send, 18,089 only receive, 402,551 do both.

## Things that need a decision or more checking
- Decided on Day 3 (docs/label_definition.md): account key = (bank, account id); the 1,968 laundering rows with no typology are reported as their own `UNLISTED` group; the 9 surplus duplicate rows (all label 0) are kept.
- Time zone: unknown. The day-1 burst is mostly Reinvestment rows, which exist only on that day; that it is simulator start-up is a GUESS.
