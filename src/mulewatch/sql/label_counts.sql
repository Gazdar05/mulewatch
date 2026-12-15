SELECT is_laundering, count(*) AS n_rows,
       round(100.0 * count(*) / sum(count(*)) OVER (), 4) AS pct
FROM transactions GROUP BY is_laundering ORDER BY is_laundering;
