-- Amount distribution per payment currency (amounts are in that currency's own units).
SELECT payment_currency,
       count(*)                              AS n,
       round(quantile_cont(amount_paid, 0.01), 2)  AS p01,
       round(quantile_cont(amount_paid, 0.50), 2)  AS p50,
       round(quantile_cont(amount_paid, 0.99), 2)  AS p99,
       round(max(amount_paid), 2)            AS max
FROM transactions GROUP BY payment_currency ORDER BY n DESC;
