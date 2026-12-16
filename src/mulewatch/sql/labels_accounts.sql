-- One row per account. Account key = (bank, account id), decided by Zayyan on 2026-12-16.
-- node_id counts accounts in order of first appearance (ts, row_id, sender before receiver),
-- so deleting later rows never renumbers an earlier account.
-- is_hub is a REPORTING tag: the accounts at the hub bank (bank 070 in HI-Small: 15 accounts,
-- one per currency). It describes the whole period, so it is never a feature.
CREATE OR REPLACE TABLE accounts AS
WITH ends AS (
    SELECT ts, row_id, 0 AS side, from_bank AS bank, from_account AS account FROM transactions
    UNION ALL
    SELECT ts, row_id, 1, to_bank, to_account FROM transactions
), first_seen AS (
    SELECT bank, account, min((ts, row_id, side)) AS first_event FROM ends GROUP BY 1, 2
)
SELECT (row_number() OVER (ORDER BY first_event) - 1)::BIGINT AS node_id,
       bank || '|' || account AS account_key,
       bank, account,
       (bank = $hub_bank) AS is_hub
FROM first_seen;
