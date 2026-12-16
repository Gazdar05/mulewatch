-- What each account did on day D, using only the transfers of day D itself, so later rows
-- cannot change it. A transfer to oneself counts once and has no counterparty.
-- Reads no label, no typology and no hub tag.
-- Needs a registered table wanted_account_days (node_id, day), from splits.load_split.
WITH today AS (
    SELECT CAST(t.ts AS DATE) AS day, f.node_id AS from_node, r.node_id AS to_node,
           (t.payment_format = $risky_format)::INT AS risky
    FROM transactions t
    JOIN accounts f ON f.bank = t.from_bank AND f.account = t.from_account
    JOIN accounts r ON r.bank = t.to_bank AND r.account = t.to_account
    WHERE CAST(t.ts AS DATE) IN (SELECT DISTINCT CAST(day AS DATE) FROM wanted_account_days)
), ends AS (
    SELECT day, from_node AS node_id, to_node AS other, risky FROM today
    UNION ALL
    SELECT day, to_node, from_node, risky FROM today WHERE from_node <> to_node
)
SELECT w.node_id, w.day, count(*) AS transfers,
       count(DISTINCT CASE WHEN e.other <> e.node_id THEN e.other END) AS counterparties,
       sum(e.risky)::BIGINT AS risky_transfers
FROM wanted_account_days w
JOIN ends e ON e.node_id = w.node_id AND e.day = CAST(w.day AS DATE)
GROUP BY 1, 2 ORDER BY 2, 1;
