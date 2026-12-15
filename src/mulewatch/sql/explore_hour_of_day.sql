SELECT hour(ts) AS hour, count(*) AS n, sum(is_laundering) AS n_laundering
FROM transactions GROUP BY 1 ORDER BY 1;
