-- Histogram of USD-to-USD amounts in log10 steps of 0.25, split by label.
-- $fmt = 'ALL' for every payment format, or one format name (e.g. 'ACH').
SELECT floor(log10(amount_paid) * 4) / 4.0 AS log10_amount_low,
       is_laundering, count(*) AS n
FROM transactions
WHERE payment_currency = 'US Dollar' AND receiving_currency = 'US Dollar'
  AND ($fmt = 'ALL' OR payment_format = $fmt)
GROUP BY 1, 2 ORDER BY 1, 2;
