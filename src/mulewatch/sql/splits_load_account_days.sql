-- The (node_id, day) pairs of one part (read from the saved Parquet file).
SELECT node_id, day FROM split_account_days WHERE part = $part ORDER BY day, node_id;
