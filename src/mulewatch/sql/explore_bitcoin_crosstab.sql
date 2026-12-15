-- Is the Bitcoin payment format tied to the Bitcoin currency?
SELECT payment_format = 'Bitcoin' AS fmt_is_bitcoin,
       payment_currency = 'Bitcoin' AS paycur_is_bitcoin,
       receiving_currency = 'Bitcoin' AS reccur_is_bitcoin,
       count(*) AS n
FROM transactions GROUP BY 1, 2, 3 ORDER BY n DESC;
