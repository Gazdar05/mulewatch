-- One row per transaction: which part it belongs to (decided by the day of its timestamp).
CREATE OR REPLACE TABLE split_transactions AS
SELECT t.row_id, d.part
FROM transaction_labels t JOIN split_days d ON d.day = CAST(t.ts AS DATE)
ORDER BY t.row_id;
