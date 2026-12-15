-- Exact duplicates over all 11 raw columns (row_id excluded).
-- Because timestamps have minute resolution, identical rows are possible without being
-- errors; this query only counts them, it does not delete anything.
WITH g AS (
    SELECT count(*) AS c
    FROM transactions
    GROUP BY ts, from_bank, from_account, to_bank, to_account, amount_received,
             receiving_currency, amount_paid, payment_currency, payment_format, is_laundering
)
SELECT
    count(*) FILTER (WHERE c > 1)              AS duplicate_groups,
    coalesce(sum(c) FILTER (WHERE c > 1), 0)   AS rows_in_duplicate_groups,
    coalesce(sum(c - 1) FILTER (WHERE c > 1), 0) AS surplus_rows
FROM g;
