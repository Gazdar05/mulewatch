-- Amount distribution per payment currency (amounts are in that currency's own units).
-- Six decimals, because typical Bitcoin amounts are far below 0.01.
SELECT payment_currency,
       count(*)                              AS n,
       round(quantile_cont(amount_paid, 0.01), 6)  AS p01,
       round(quantile_cont(amount_paid, 0.50), 6)  AS p50,
       round(quantile_cont(amount_paid, 0.99), 6)  AS p99,
       round(max(amount_paid), 6)            AS max
FROM transactions GROUP BY payment_currency ORDER BY n DESC;
