-- Accounts that only send, only receive, or both (account key = bank + account id).
WITH s AS (SELECT DISTINCT from_bank AS bank, from_account AS account FROM transactions),
     r AS (SELECT DISTINCT to_bank AS bank, to_account AS account FROM transactions)
SELECT
  count(*) FILTER (WHERE s.account IS NOT NULL AND r.account IS NULL) AS sender_only,
  count(*) FILTER (WHERE s.account IS NULL AND r.account IS NOT NULL) AS receiver_only,
  count(*) FILTER (WHERE s.account IS NOT NULL AND r.account IS NOT NULL) AS both
FROM s FULL OUTER JOIN r ON s.bank = r.bank AND s.account = r.account;
