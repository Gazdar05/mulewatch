SELECT CAST(ts AS DATE) AS day, count(*) AS n_rows, sum(is_laundering) AS n_laundering
FROM transactions GROUP BY 1 ORDER BY 1;
