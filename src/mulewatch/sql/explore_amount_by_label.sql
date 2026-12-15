-- Laundering vs normal amounts, USD-to-USD rows only (one currency so amounts are comparable).
-- $fmt = 'ALL' for every payment format, or one format name (e.g. 'ACH').
SELECT is_laundering, count(*) AS n,
       round(quantile_cont(amount_paid, 0.10), 2) AS p10,
       round(quantile_cont(amount_paid, 0.50), 2) AS p50,
       round(quantile_cont(amount_paid, 0.90), 2) AS p90,
       round(max(amount_paid), 2) AS max
FROM transactions
WHERE payment_currency = 'US Dollar' AND receiving_currency = 'US Dollar'
  AND ($fmt = 'ALL' OR payment_format = $fmt)
GROUP BY 1 ORDER BY 1;
