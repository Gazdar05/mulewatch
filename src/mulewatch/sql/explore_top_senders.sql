-- The heaviest sending accounts (key = bank + account id), with their label and format mix.
SELECT from_bank AS bank, from_account AS account, count(*) AS n_sent,
       round(100.0 * count(*) / (SELECT count(*) FROM transactions), 2) AS pct_of_all_rows,
       sum(is_laundering) AS n_laundering,
       count(DISTINCT to_account) AS distinct_receivers,
       count(DISTINCT payment_format) AS n_formats,
       min(payment_format) AS a_format,
       count(*) FILTER (WHERE ts < '2022-09-02') AS n_on_first_day
FROM transactions GROUP BY 1, 2 ORDER BY n_sent DESC LIMIT 5;
