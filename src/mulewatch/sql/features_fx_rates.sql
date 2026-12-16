-- What one unit of each currency is worth in US dollars, learned from TRAIN transfers that have
-- dollars on exactly one side: total dollars / total currency. Exact decimals, so the answer is
-- the same on every run. Needs a registered table train_transactions (row_id).
WITH direct AS (
    SELECT receiving_currency AS currency, amount_received AS amount, amount_paid AS dollars
    FROM transactions JOIN train_transactions USING (row_id)
    WHERE payment_currency = 'US Dollar' AND receiving_currency <> 'US Dollar'
    UNION ALL
    SELECT payment_currency, amount_paid, amount_received
    FROM transactions JOIN train_transactions USING (row_id)
    WHERE receiving_currency = 'US Dollar' AND payment_currency <> 'US Dollar'
)
SELECT currency, count(*) AS transfers,
       sum(CAST(dollars AS DECIMAL(24, 6)))::DOUBLE / sum(CAST(amount AS DECIMAL(24, 6)))::DOUBLE AS usd
FROM direct GROUP BY 1
UNION ALL SELECT 'US Dollar', NULL, 1.0
ORDER BY currency;
