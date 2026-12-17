-- Day 12: one edge per transfer, for the per-day GNN graph (docs/graph_definition.md).
-- Inputs: transactions, transaction_labels (only its node ids), part_rows (row_id of one part),
-- fx_rates (currency, usd; learned from TRAIN rows on Day 6).
-- Never selected here: the laundering flag, its copy in transaction_labels, typology, bank and
-- account ids, the hour of day and the currency (tests/test_graph.py checks the text).
SELECT t.row_id,
       n.from_node AS src,
       n.to_node AS dst,
       date_diff('minute', TIMESTAMP '2022-09-01 00:00:00', t.ts)::BIGINT AS t,
       CASE WHEN x.usd IS NULL THEN error('no TRAIN rate for currency ' || t.payment_currency)
            ELSE round(t.amount_paid * x.usd, 2) END::DOUBLE AS usd,
       t.payment_format,
       (n.from_node = n.to_node)::TINYINT AS self_transfer
FROM part_rows p
JOIN transactions t USING (row_id)
JOIN transaction_labels n USING (row_id)
LEFT JOIN fx_rates x ON x.currency = t.payment_currency
ORDER BY t, row_id;
