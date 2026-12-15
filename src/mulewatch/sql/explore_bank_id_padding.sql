-- Would storing bank ids as numbers merge different ids? (n_if_numeric < n_bank_ids means yes)
WITH b AS (SELECT from_bank AS bank FROM transactions UNION SELECT to_bank FROM transactions)
SELECT count(*) AS n_bank_ids, count(DISTINCT ltrim(bank, '0')) AS n_if_numeric FROM b;
