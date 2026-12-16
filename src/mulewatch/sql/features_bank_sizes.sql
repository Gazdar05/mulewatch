-- Accounts per bank in a COUNTING WINDOW: transfers before $count_end (Sep 1-2). These are TRAIN
-- transfers, but the window only serves to count accounts; it is not a set of rows a model learns
-- from. Counting later days would let an early row see the future. Needs a registered table
-- train_transactions (row_id).
SELECT bank, count(*) AS accounts FROM (
    SELECT from_bank AS bank, from_account AS account
    FROM transactions JOIN train_transactions USING (row_id) WHERE ts < CAST($count_end AS TIMESTAMP)
    UNION
    SELECT to_bank, to_account
    FROM transactions JOIN train_transactions USING (row_id) WHERE ts < CAST($count_end AS TIMESTAMP)
) GROUP BY 1 ORDER BY 1;
