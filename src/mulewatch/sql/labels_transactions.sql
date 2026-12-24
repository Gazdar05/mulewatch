-- One row per transaction (same row_id as `transactions`). label = the raw is_laundering flag.
-- typology: the listed attempt type, 'UNLISTED' for laundering rows in no listed attempt,
-- empty for normal rows and for sealed rows (label not loaded). typology is for REPORTING only, never a feature.
-- Needs the `accounts` table and a registered table `laundering_tags` (row_id, typology).
CREATE OR REPLACE TABLE transaction_labels AS
SELECT t.row_id, t.ts,
       f.node_id AS from_node, r.node_id AS to_node,
       t.is_laundering AS label,
       CASE WHEN t.is_laundering = 1 THEN coalesce(g.typology, 'UNLISTED') END AS typology
FROM transactions t
JOIN accounts f ON f.bank = t.from_bank AND f.account = t.from_account
JOIN accounts r ON r.bank = t.to_bank AND r.account = t.to_account
LEFT JOIN laundering_tags g ON g.row_id = t.row_id
ORDER BY t.row_id;
