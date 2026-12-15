-- Which payment formats are self-transfers (same bank and account on both sides)?
SELECT payment_format,
       count(*) FILTER (WHERE from_bank = to_bank AND from_account = to_account) AS self_transfers,
       count(*) AS n
FROM transactions GROUP BY payment_format ORDER BY n DESC;
