-- How money moves, laundering vs normal: across banks, across currencies, or to itself.
SELECT is_laundering, count(*) AS n,
       count(*) FILTER (WHERE from_bank <> to_bank) AS cross_bank,
       count(*) FILTER (WHERE payment_currency <> receiving_currency) AS cross_currency,
       count(*) FILTER (WHERE from_bank = to_bank AND from_account = to_account) AS self_transfers
FROM transactions GROUP BY 1 ORDER BY 1;
