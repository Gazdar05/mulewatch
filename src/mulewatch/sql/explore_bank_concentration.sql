WITH b AS (SELECT from_bank, count(*) AS n FROM transactions GROUP BY 1),
     ranked AS (SELECT n, row_number() OVER (ORDER BY n DESC) AS rk,
                       sum(n) OVER (ORDER BY n DESC) AS cum, sum(n) OVER () AS total FROM b)
SELECT (SELECT count(*) FROM b)                                      AS n_sending_banks,
       (SELECT round(100.0 * max(cum) / max(total), 2) FROM ranked WHERE rk <= 10)  AS pct_sent_by_top10,
       (SELECT round(100.0 * max(cum) / max(total), 2) FROM ranked WHERE rk <= 100) AS pct_sent_by_top100,
       (SELECT count(*) FROM b WHERE n = 1)                          AS banks_with_one_sent_txn;
