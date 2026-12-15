-- "Accounts" can mean the account id alone or the (bank, account) pair. Report both.
WITH ends AS (
    SELECT from_bank AS bank, from_account AS account FROM transactions
    UNION ALL
    SELECT to_bank, to_account FROM transactions
)
SELECT
    (SELECT count(DISTINCT account) FROM ends)            AS distinct_account_ids,
    (SELECT count(*) FROM (SELECT DISTINCT bank, account FROM ends)) AS distinct_bank_account_pairs,
    (SELECT count(DISTINCT bank) FROM ends)               AS distinct_banks,
    (SELECT count(DISTINCT from_account) FROM transactions) AS distinct_senders,
    (SELECT count(DISTINCT to_account) FROM transactions)   AS distinct_receivers;
