SELECT payment_currency,
       count(*) AS n, sum(is_laundering) AS n_laundering,
       round(100.0 * sum(is_laundering) / count(*), 4) AS pct_laundering
FROM transactions GROUP BY payment_currency ORDER BY n DESC;
