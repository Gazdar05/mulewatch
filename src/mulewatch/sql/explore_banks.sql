-- Sending volume per bank: how concentrated is it?
WITH b AS (
    SELECT from_bank AS bank, count(*) AS n_sent FROM transactions GROUP BY 1
), r AS (
    SELECT to_bank AS bank, count(*) AS n_received FROM transactions GROUP BY 1
)
SELECT b.bank, b.n_sent, coalesce(r.n_received, 0) AS n_received,
       round(100.0 * b.n_sent / sum(b.n_sent) OVER (), 2) AS pct_of_sent
FROM b LEFT JOIN r USING (bank) ORDER BY b.n_sent DESC LIMIT 10;
