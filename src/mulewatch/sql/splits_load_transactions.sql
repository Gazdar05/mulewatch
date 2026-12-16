-- The row ids of one part (read from the saved Parquet file).
SELECT row_id FROM split_transactions WHERE part = $part ORDER BY row_id;
