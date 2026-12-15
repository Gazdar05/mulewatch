-- If "Amount Received" is in "Receiving Currency" and "Amount Paid" in "Payment Currency",
-- received/paid for one currency pair should look like a tight exchange rate.
SELECT payment_currency, receiving_currency, count(*) AS n,
       round(quantile_cont(amount_received / amount_paid, 0.05), 6) AS ratio_p05,
       round(quantile_cont(amount_received / amount_paid, 0.50), 6) AS ratio_p50,
       round(quantile_cont(amount_received / amount_paid, 0.95), 6) AS ratio_p95
FROM transactions
WHERE payment_currency <> receiving_currency
GROUP BY 1, 2 HAVING count(*) >= 1000 ORDER BY n DESC LIMIT 12;
