-- Hour 0 holds far more rows than any other hour. Is it one minute (00:00) or spread out?
SELECT minute(ts) AS minute_of_hour0, count(*) AS n, count(DISTINCT CAST(ts AS DATE)) AS days_present
FROM transactions WHERE hour(ts) = 0 GROUP BY 1 ORDER BY n DESC LIMIT 5;
