-- REPORTING only. For every positive account-day: does it touch a laundering attempt that
-- began before the first day of its part? ("continuing": the model may have seen the start.)
-- Unlisted laundering rows belong to no attempt, so they are never "continuing".
-- Needs a registered table laundering_attempts (row_id, attempt_id).
CREATE OR REPLACE TABLE split_positive_overlap AS
WITH att AS (
    SELECT a.attempt_id, CAST(t.ts AS DATE) AS day, t.from_node, t.to_node
    FROM laundering_attempts a JOIN transaction_labels t ON t.row_id = a.row_id
), started AS (SELECT attempt_id, min(day) AS start_day FROM att GROUP BY 1),
first_day AS (SELECT part, min(day) AS first_day FROM split_days GROUP BY 1),
ends AS (
    SELECT from_node AS node_id, day, attempt_id FROM att
    UNION ALL
    SELECT to_node, day, attempt_id FROM att
), cont AS (
    SELECT e.node_id, e.day, bool_or(s.start_day < f.first_day) AS continuing
    FROM ends e
    JOIN started s ON s.attempt_id = e.attempt_id
    JOIN split_days d ON d.day = e.day
    JOIN first_day f ON f.part = d.part
    GROUP BY 1, 2
)
SELECT l.node_id, l.day, d.part, coalesce(c.continuing, false) AS continuing
FROM account_day_labels l
JOIN split_days d ON d.day = l.day
LEFT JOIN cont c ON c.node_id = l.node_id AND c.day = l.day
WHERE l.label = 1
ORDER BY l.day, l.node_id;
