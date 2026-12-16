-- One row per (account, calendar day) in which the account sent or received at least one
-- transaction. label = 1 if any of those transactions that day is laundering ("detect today").
-- The label depends only on rows of that day, so deleting later rows cannot change it.
-- Role flags, pass_through, touches_* and only_via_hub are REPORTING columns, never features.
-- pass_through: the account received laundering, then sent laundering later the same day.
-- only_via_hub: positive only because it received laundering from hub accounts.
CREATE OR REPLACE TABLE account_day_labels AS
WITH events AS (
    SELECT l.ts, CAST(l.ts AS DATE) AS day, l.from_node AS node_id, 'sent' AS role, l.label,
           l.typology, h.is_hub AS other_is_hub
    FROM transaction_labels l JOIN accounts h ON h.node_id = l.to_node
    UNION ALL
    SELECT l.ts, CAST(l.ts AS DATE), l.to_node, 'received', l.label,
           l.typology, h.is_hub
    FROM transaction_labels l JOIN accounts h ON h.node_id = l.from_node
)
SELECT node_id, day,
       max(label)::TINYINT AS label,
       max(CASE WHEN role = 'sent' AND label = 1 THEN 1 ELSE 0 END)::TINYINT AS sent_laundering,
       max(CASE WHEN role = 'received' AND label = 1 THEN 1 ELSE 0 END)::TINYINT AS received_laundering,
       CASE WHEN min(ts) FILTER (WHERE role = 'received' AND label = 1)
                 < max(ts) FILTER (WHERE role = 'sent' AND label = 1)
            THEN 1 ELSE 0 END::TINYINT AS pass_through,
       max(CASE WHEN label = 1 AND typology <> 'UNLISTED' THEN 1 ELSE 0 END)::TINYINT AS touches_listed,
       max(CASE WHEN label = 1 AND typology = 'UNLISTED' THEN 1 ELSE 0 END)::TINYINT AS touches_unlisted,
       CASE WHEN max(label) = 1
                 AND max(CASE WHEN role = 'sent' AND label = 1 THEN 1 ELSE 0 END) = 0
                 AND max(CASE WHEN role = 'received' AND label = 1 AND other_is_hub THEN 1 ELSE 0 END) = 1
                 AND max(CASE WHEN role = 'received' AND label = 1 AND NOT other_is_hub THEN 1 ELSE 0 END) = 0
            THEN 1 ELSE 0 END::TINYINT AS only_via_hub
FROM events
GROUP BY node_id, day
ORDER BY day, node_id;
