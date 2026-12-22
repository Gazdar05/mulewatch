-- Every account active on one day with its label and the reporting tag "listed" (never a model input).
-- label = 1 if any transfer it sent or received that day is laundering. Empty on a sealed day.
-- Needs `day_accounts` (node_id, day), and transaction_labels.
WITH ends AS (
    SELECT from_node AS node_id, label, typology FROM transaction_labels
    WHERE ts >= CAST($day AS TIMESTAMP) AND ts < CAST($day AS TIMESTAMP) + INTERVAL 1 DAY
    UNION ALL
    SELECT to_node, label, typology FROM transaction_labels
    WHERE ts >= CAST($day AS TIMESTAMP) AND ts < CAST($day AS TIMESTAMP) + INTERVAL 1 DAY
)
SELECT node_id, CAST($day AS TIMESTAMP) AS day, max(label)::TINYINT AS label,
       coalesce(bool_or(label = 1 AND typology <> 'UNLISTED'), false) AS listed
FROM ends GROUP BY 1 ORDER BY 1;
