-- How many accounts send or receive at least one laundering transaction (whole period)?
-- Account key = bank + account id. This is the brief's example label rule, measured on ALL
-- days, so it is a count for understanding, not yet a leak-free training label.
WITH ends AS (
    SELECT from_bank AS bank, from_account AS account, is_laundering FROM transactions
    UNION ALL
    SELECT to_bank, to_account, is_laundering FROM transactions
), a AS (SELECT bank, account, max(is_laundering) AS touches FROM ends GROUP BY 1, 2)
SELECT count(*) AS n_accounts, sum(touches)::BIGINT AS n_touching_laundering,
       round(100.0 * sum(touches) / count(*), 3) AS pct
FROM a;
