# Day 1: HI-Small load and validation

Measured on 2026-12-15 with `scripts/validate_hi_small.py` on `HI-Small_Trans.csv` and
`HI-Small_Patterns.txt` from Kaggle `ealtman2019/ibm-transactions-for-anti-money-laundering-aml`
(byte sizes match the Kaggle file listing). Dataset licence: CDLA-Sharing-1.0, read before
redistributing anything derived. Raw data stays in gitignored `data/`.

## Raw columns (printed from the file header, in order)
`Timestamp, From Bank, Account, To Bank, Account, Amount Received, Receiving Currency,
Amount Paid, Payment Currency, Payment Format, Is Laundering`

Note `Account` appears twice (sender, receiver). The loader sets explicit names:
`ts, from_bank, from_account, to_bank, to_account, amount_received, receiving_currency,
amount_paid, payment_currency, payment_format, is_laundering`, plus `row_id` (file position).
Bank ids keep leading zeros, so they are VARCHAR. Timestamps are `yyyy/MM/dd HH:mm`.

## Row counts vs the paper
Paper: Altman et al., arXiv:2306.16424v3, Table 4 (values relayed from the arXiv HTML
version by a fetch agent; not yet checked by hand against the PDF).

| | Paper, HI-Small | Measured |
|---|---|---|
| Days spanned | 10 | 18 calendar days |
| Bank accounts | 515K | 515,080 distinct account ids (515,088 distinct bank+account pairs) |
| Transactions | 5M | 5,078,345 |
| Laundering transactions | 3.6K | 5,177 |
| Laundering rate | 1 per 981 | 5,078,345 / 5,177 = 1 per 981 |

The paper's "3.6K" disagrees with its own "1 per 981"; the measured 5,177 agrees with 981.
We use the measured count. Positive rate: 0.1019% of transactions.

## Validation results
- No nulls in any column. The strict typed load skipped no rows.
- Exact duplicates: 9 groups, 9 surplus rows, all with `is_laundering = 0`. Not removed.
- Timestamps: 2022-09-01 00:00 to 2022-09-18 16:18, minute resolution. The file is NOT sorted
  by time (2,418,736 backwards steps), so always sort explicitly.
- Amounts: all positive, max about 1.05e12; 2,464 rows above 1e9. 0 same-currency rows with
  received != paid; 72,170 cross-currency rows. 591,212 self-transfers (same bank and account).
- Patterns file: 370 attempts, 3,209 transaction lines (FAN-OUT 342, CYCLE 287,
  GATHER-SCATTER 716, STACK 466, RANDOM 191, BIPARTITE 263, FAN-IN 318, SCATTER-GATHER 626)
  against 5,177 laundering rows. The patterns file does not cover every laundering row. Resolved on
  2026-12-16: all 3,209 lines match a laundering row, 1,968 laundering rows are in no listed
  attempt (see docs/data_dictionary.md).

## Issue for Day 4 (temporal split)
Volume is very uneven by day. 2022-09-01 to 09-10 hold almost all rows (207K to 1.11M per day);
09-11 to 09-18 hold 1,108 rows in total, 655 of them laundering. A split by equal calendar
days puts a tiny, laundering-heavy tail in the test set. Choose the cut points by row and
positive counts, not by days, and say so in the leakage checklist.
