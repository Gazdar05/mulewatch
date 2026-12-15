SELECT 'payment_format' AS col, payment_format AS value, count(*) AS n FROM transactions GROUP BY 2
UNION ALL
SELECT 'receiving_currency', receiving_currency, count(*) FROM transactions GROUP BY 2
UNION ALL
SELECT 'payment_currency', payment_currency, count(*) FROM transactions GROUP BY 2
ORDER BY col, n DESC;
