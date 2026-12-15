-- Every sending account at one bank ($bank), heaviest first.
SELECT from_account AS account, count(*) AS n_sent,
       sum(is_laundering)::BIGINT AS n_laundering,
       count(DISTINCT payment_currency) AS n_currencies,
       min(payment_currency) AS currency
FROM transactions WHERE from_bank = $bank GROUP BY 1 ORDER BY n_sent DESC;
