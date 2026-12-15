-- Payment formats per day: are any formats limited to part of the period?
SELECT CAST(ts AS DATE) AS day, payment_format,
       count(*) AS n, sum(is_laundering)::BIGINT AS n_laundering
FROM transactions GROUP BY 1, 2 ORDER BY 1, 2;
