-- Day 1 (2022-09-01) per hour: Reinvestment rows vs everything else.
SELECT hour(ts) AS hour,
       count(*) FILTER (WHERE payment_format = 'Reinvestment')  AS n_reinvestment,
       count(*) FILTER (WHERE payment_format <> 'Reinvestment') AS n_other
FROM transactions WHERE ts < '2022-09-02' GROUP BY 1 ORDER BY 1;
