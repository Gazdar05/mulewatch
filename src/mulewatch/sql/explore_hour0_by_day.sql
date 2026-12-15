-- Hour 0 vs the rest of each day: is the excess in hour 0 concentrated on a few days?
SELECT CAST(ts AS DATE) AS day,
       count(*) FILTER (WHERE hour(ts) = 0)  AS n_hour0,
       count(*) FILTER (WHERE hour(ts) <> 0) AS n_other_hours,
       round(count(*) FILTER (WHERE hour(ts) <> 0) / 23.0) AS avg_per_other_hour
FROM transactions WHERE ts < '2022-09-11' GROUP BY 1 ORDER BY 1;
