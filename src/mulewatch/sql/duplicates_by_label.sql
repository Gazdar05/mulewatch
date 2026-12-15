-- Same duplicate groups, split by label, to see whether duplicates touch laundering rows.
WITH g AS (
    SELECT is_laundering, count(*) AS c
    FROM transactions
    GROUP BY ts, from_bank, from_account, to_bank, to_account, amount_received,
             receiving_currency, amount_paid, payment_currency, payment_format, is_laundering
)
SELECT is_laundering,
       count(*) FILTER (WHERE c > 1)                AS duplicate_groups,
       coalesce(sum(c - 1) FILTER (WHERE c > 1), 0) AS surplus_rows
FROM g GROUP BY is_laundering ORDER BY is_laundering;
