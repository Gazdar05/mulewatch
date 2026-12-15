SELECT count(*) AS n_rows, min(row_id) AS min_row_id, max(row_id) AS max_row_id
FROM transactions;
