# Data dictionary: HI-Small_Trans.csv

Measured 2026-12-16 on the 5,078,345-row table `transactions` (see docs/day1_validation.md).
Queries: `src/mulewatch/sql/explore_*.sql`; runner: `scripts/explore_hi_small.py`.

Meaning labels: **CONFIRMED** = checked against the data in this repo. **GUESS** = plausible reading, not verified; do not rely on it. The paper's own field descriptions were not read for this document.

| Raw header | Table column | Type | Meaning | Examples / observed range | Notes |
|---|---|---|---|---|---|
| (none) | `row_id` | BIGINT | Position in the CSV, 0-based. Added by our loader. | 0 to 5,078,344 | The file is not time-sorted. Sort by `ts` (then `row_id`) explicitly. |
| Timestamp | `ts` | TIMESTAMP | Time of the transaction, minute resolution. | 2022-09-01 00:00 to 2022-09-18 16:18 | Format `yyyy/MM/dd HH:mm`. Time zone unknown (GUESS: none, simulated clock). Day 1 hour 0 holds 344,208 rows vs 33,509 average per other hour that day. |
| From Bank | `from_bank` | VARCHAR | Bank id of the sender. **CONFIRMED** sender: in FAN-OUT pattern blocks there is exactly 1 sending account per block. | `010`, `03208`, `021174` | Keep as text: leading zeros, variable length. 30,528 distinct sending banks. |
| Account (1st) | `from_account` | VARCHAR | Sender account id (unique within a bank id, see notes). | `8000EBD30` | Hex-like text. |
| To Bank | `to_bank` | VARCHAR | Bank id of the receiver. **CONFIRMED** receiver: in FAN-IN blocks there is exactly 1 receiving account per block. | `010`, `001` | |
| Account (2nd) | `to_account` | VARCHAR | Receiver account id. | `8000F5340` | The raw header names both account columns `Account`. |
| Amount Received | `amount_received` | DOUBLE | Amount credited, in `receiving_currency`. **CONFIRMED**: for each currency pair received/paid is a near-constant rate (e.g. paid US Dollar, received Euro: median 0.8534, 5th-95th percentile 0.8533 to 0.8534). | 0.000001 to 1.05e12 | Heavy right tail: 2,464 rows above 1e9 in `amount_paid`. Amounts are not comparable across currencies. |
| Receiving Currency | `receiving_currency` | VARCHAR | Currency of `amount_received`. | 15 values, e.g. US Dollar (1,879,341 rows), Euro, Bitcoin | |
| Amount Paid | `amount_paid` | DOUBLE | Amount debited, in `payment_currency`. | 0.000001 to 1.05e12 | Equals `amount_received` in all same-currency rows (0 mismatches). |
| Payment Currency | `payment_currency` | VARCHAR | Currency of `amount_paid`. | 15 values (same set) | 72,170 rows have different payment and receiving currency. |
| Payment Format | `payment_format` | VARCHAR | Channel of the payment. | Cheque 1,864,331; Credit Card 1,323,324; ACH 600,797; Cash 490,891; Reinvestment 481,056; Wire 171,855; Bitcoin 146,091 | All 481,056 Reinvestment rows are self-transfers (same bank and account both sides). Meaning of "Reinvestment" beyond that is a GUESS. |
| Is Laundering | `is_laundering` | TINYINT | 1 if the transaction is flagged as laundering. | 0: 5,073,168; 1: 5,177 (0.1019%) | Transaction-level flag. Whether it is "any transaction inside a laundering pattern" is a GUESS: the patterns file lists only 3,209 lines (see docs/day1_validation.md), so the two do not obviously match. Day 3 must resolve this before defining the account label. |

## Accounts
There is no account table in what we downloaded (the HI-Small accounts file was not fetched). An account key is (bank, account id).
- 515,080 distinct account ids; 515,088 distinct (bank, account) pairs. 8 account ids appear under two bank ids (4 pairs of bank ids, e.g. `0027755` and `0028248`, each shared by two accounts). Day 3 must pick the account key; the difference is negligible in size but must be decided and written down.
- Roles by (bank, account): 94,448 only send, 18,089 only receive, 402,551 do both.

## Things that need a decision or more checking
- Account key (id vs bank+account): Day 3.
- Meaning of `is_laundering` vs the patterns file: Day 3.
- Duplicate rows (9 surplus rows, all label 0): kept so far.
- Time zone and the day-1 hour-0 burst: unexplained; likely a simulation start-up artefact (GUESS).
