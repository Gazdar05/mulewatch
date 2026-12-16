-- Laundering rate per payment format, over TRAIN rows only, riskiest first.
-- Needs a registered table train_transactions (row_id), from splits.load_split('train').
SELECT t.payment_format, count(*) AS transfers,
       sum(t.is_laundering)::BIGINT AS laundering,
       avg(t.is_laundering) AS rate
FROM transactions t JOIN train_transactions USING (row_id)
GROUP BY 1 ORDER BY rate DESC, payment_format;
