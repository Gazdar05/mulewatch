-- Sending banks ranked by volume, with the cumulative share of all transactions they send.
WITH b AS (SELECT from_bank, count(*) AS n FROM transactions GROUP BY 1),
     r AS (SELECT n, row_number() OVER (ORDER BY n DESC, from_bank) AS bank_rank FROM b)
SELECT bank_rank, n,
       round(100.0 * sum(n) OVER (ORDER BY bank_rank) / sum(n) OVER (), 4) AS cum_pct
FROM r ORDER BY bank_rank;
