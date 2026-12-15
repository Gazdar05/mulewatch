-- Account ids that appear under more than one bank id (bank+account pairs exceed ids by 8).
WITH ends AS (
    SELECT from_bank AS bank, from_account AS account FROM transactions
    UNION ALL SELECT to_bank, to_account FROM transactions
), p AS (SELECT DISTINCT bank, account FROM ends)
SELECT account, count(*) AS n_banks, string_agg(bank, ',' ORDER BY bank) AS banks
FROM p GROUP BY account HAVING count(*) > 1 ORDER BY account;
