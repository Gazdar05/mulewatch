-- The account-day split as plain numbers in a fixed order, for the checksum.
SELECT node_id::BIGINT AS node_id, (day - DATE '1970-01-01')::BIGINT AS day_number,
       (CASE part WHEN 'train' THEN 0 WHEN 'validation' THEN 1 WHEN 'test' THEN 2 ELSE 3 END)::BIGINT AS part_code
FROM split_account_days ORDER BY day, node_id;
