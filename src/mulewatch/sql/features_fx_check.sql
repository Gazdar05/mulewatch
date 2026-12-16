-- How well do TRAIN rates fit another part? For transfers that change currency, both sides should
-- be worth the same dollars. Counts only transfers above 100 dollars (tiny amounts are rounded).
-- Needs registered tables part_transactions (row_id) and fx_rates (currency, usd).
SELECT count(*) AS transfers, max(abs(t.amount_paid * p.usd / (t.amount_received * r.usd) - 1)) AS worst_error
FROM transactions t JOIN part_transactions USING (row_id)
JOIN fx_rates p ON p.currency = t.payment_currency
JOIN fx_rates r ON r.currency = t.receiving_currency
WHERE t.payment_currency <> t.receiving_currency AND t.amount_paid * p.usd > 100;
