-- How many accounts have 1, 2-3, 4-7, 8-15, ... transactions? (account key = bank + account id)
WITH s AS (SELECT count(*) AS n FROM transactions GROUP BY from_bank, from_account),
     r AS (SELECT count(*) AS n FROM transactions GROUP BY to_bank, to_account)
SELECT 'sent' AS side, power(2, floor(log2(n)))::BIGINT AS bucket_low, count(*) AS n_accounts
FROM s GROUP BY 2
UNION ALL
SELECT 'received', power(2, floor(log2(n)))::BIGINT, count(*) FROM r GROUP BY 2
ORDER BY side, bucket_low;
