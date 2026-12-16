-- One row per active account-day: which part it belongs to (decided by its day).
CREATE OR REPLACE TABLE split_account_days AS
SELECT l.node_id, l.day, d.part
FROM account_day_labels l JOIN split_days d ON d.day = l.day
ORDER BY l.day, l.node_id;
