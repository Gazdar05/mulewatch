-- The heaviest sending accounts (key = bank + account id).
SELECT from_bank AS bank, from_account AS account, count(*) AS n_sent,
       round(100.0 * count(*) / (SELECT count(*) FROM transactions), 2) AS pct_of_all_rows,
       sum(is_laundering)::BIGINT AS n_laundering,
       count(DISTINCT (to_bank, to_account)) AS distinct_receivers,
       string_agg(DISTINCT payment_format, ', ' ORDER BY payment_format) AS formats,
       string_agg(DISTINCT payment_currency, ', ' ORDER BY payment_currency) AS currencies
FROM transactions GROUP BY 1, 2 ORDER BY n_sent DESC LIMIT 5;
