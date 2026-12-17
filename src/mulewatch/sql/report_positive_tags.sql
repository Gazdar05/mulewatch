-- REPORTING ONLY (Day 10): for every positive account-day of one part, the pattern type and the
-- payment format of each laundering transfer it sent or received that day. One row per distinct
-- (account-day, type, format). Never a model input.
-- Needs a registered table wanted_account_days (node_id, day), from splits.load_split.
WITH laundering AS (
    SELECT l.from_node, l.to_node, CAST(l.ts AS DATE) AS day, l.typology, t.payment_format
    FROM transaction_labels l
    JOIN transactions t USING (row_id)
    WHERE l.label = 1
), touched AS (
    SELECT from_node AS node_id, day, typology, payment_format FROM laundering
    UNION ALL
    SELECT to_node AS node_id, day, typology, payment_format FROM laundering
)
SELECT DISTINCT w.node_id, CAST(w.day AS TIMESTAMP) AS day, x.typology, x.payment_format
FROM wanted_account_days w
JOIN touched x ON x.node_id = w.node_id AND x.day = CAST(w.day AS DATE)
ORDER BY 1, 2, 3, 4;
