-- Is a currency's laundering share just the ACH effect? Laundering share inside ACH rows only.
SELECT payment_currency,
       count(*) FILTER (WHERE payment_format = 'ACH')                         AS n_ach,
       (sum(is_laundering) FILTER (WHERE payment_format = 'ACH'))::BIGINT     AS n_laundering_in_ach,
       round(100.0 * sum(is_laundering) FILTER (WHERE payment_format = 'ACH')
             / nullif(count(*) FILTER (WHERE payment_format = 'ACH'), 0), 4)             AS pct_laundering_in_ach,
       sum(is_laundering)::BIGINT                                             AS n_laundering_all
FROM transactions GROUP BY 1 ORDER BY pct_laundering_in_ach DESC NULLS LAST;
