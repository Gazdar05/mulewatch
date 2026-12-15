-- Which formats make up the 00:00 rows?
SELECT payment_format, count(*) AS n_at_0000
FROM transactions WHERE hour(ts) = 0 AND minute(ts) = 0
GROUP BY 1 ORDER BY n_at_0000 DESC;
