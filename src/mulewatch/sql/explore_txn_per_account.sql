-- Transactions per account (account key = bank + account id), sent and received.
WITH s AS (SELECT from_bank AS bank, from_account AS account, count(*) AS n FROM transactions GROUP BY 1, 2),
     r AS (SELECT to_bank AS bank, to_account AS account, count(*) AS n FROM transactions GROUP BY 1, 2)
SELECT 'sent' AS side, count(*) AS n_accounts, min(n) AS min, quantile_cont(n, 0.5) AS p50,
       quantile_cont(n, 0.9) AS p90, quantile_cont(n, 0.99) AS p99, max(n) AS max FROM s
UNION ALL
SELECT 'received', count(*), min(n), quantile_cont(n, 0.5), quantile_cont(n, 0.9),
       quantile_cont(n, 0.99), max(n) FROM r;
