-- Counts per part, for the manifest, the docs and the notebook. All counts, no model results.
WITH tx AS (
    SELECT s.part, count(*) AS transfers, sum(t.label)::BIGINT AS laundering_transfers
    FROM split_transactions s JOIN transaction_labels t ON t.row_id = s.row_id GROUP BY 1
), ad AS (
    SELECT s.part, count(*) AS active_account_days, sum(l.label)::BIGINT AS positive_account_days,
           count(DISTINCT s.node_id) FILTER (WHERE l.label = 1) AS positive_accounts,
           count(*) FILTER (WHERE a.is_hub) AS hub_account_days,
           count(*) FILTER (WHERE a.is_hub AND l.label = 1) AS hub_positive_days
    FROM split_account_days s
    JOIN account_day_labels l ON l.node_id = s.node_id AND l.day = s.day
    JOIN accounts a ON a.node_id = s.node_id GROUP BY 1
), dy AS (
    SELECT part, min(day)::VARCHAR AS first_day, max(day)::VARCHAR AS last_day, count(*) AS n_days
    FROM split_days GROUP BY 1
), ov AS (
    SELECT part, count(*) FILTER (WHERE continuing) AS continuing_positive_account_days
    FROM split_positive_overlap GROUP BY 1
)
SELECT dy.part, dy.first_day, dy.last_day, dy.n_days,
       coalesce(tx.transfers, 0) AS transfers, coalesce(tx.laundering_transfers, 0) AS laundering_transfers,
       coalesce(ad.active_account_days, 0) AS active_account_days,
       coalesce(ad.positive_account_days, 0) AS positive_account_days,
       coalesce(ad.positive_accounts, 0) AS positive_accounts,
       coalesce(ad.hub_account_days, 0) AS hub_account_days,
       coalesce(ad.hub_positive_days, 0) AS hub_positive_days,
       coalesce(ov.continuing_positive_account_days, 0) AS continuing_positive_account_days
FROM dy LEFT JOIN tx USING (part) LEFT JOIN ad USING (part) LEFT JOIN ov USING (part)
ORDER BY CASE dy.part WHEN 'train' THEN 0 WHEN 'validation' THEN 1 WHEN 'test' THEN 2 ELSE 3 END;
