-- Which part each calendar day belongs to. Whole days only, so the cut is always at midnight.
-- train <= train_end < validation <= val_end < test <= test_end < stress (the sparse tail).
-- 'stress' is never part of the main score; it is reported separately (decided 2026-12-16).
CREATE OR REPLACE TABLE split_days AS
SELECT day,
       CASE WHEN day <= CAST($train_end AS DATE) THEN 'train'
            WHEN day <= CAST($val_end AS DATE) THEN 'validation'
            WHEN day <= CAST($test_end AS DATE) THEN 'test'
            ELSE 'stress' END AS part
FROM (SELECT DISTINCT CAST(ts AS DATE) AS day FROM transaction_labels)
ORDER BY day;
