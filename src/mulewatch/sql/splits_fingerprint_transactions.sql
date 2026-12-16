-- The transaction split as plain numbers in a fixed order, for the checksum.
SELECT row_id::BIGINT AS row_id,
       (CASE part WHEN 'train' THEN 0 WHEN 'validation' THEN 1 WHEN 'test' THEN 2 ELSE 3 END)::BIGINT AS part_code
FROM split_transactions ORDER BY row_id;
