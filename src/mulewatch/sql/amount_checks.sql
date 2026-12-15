SELECT
    min(amount_received) AS min_received, max(amount_received) AS max_received,
    min(amount_paid)     AS min_paid,     max(amount_paid)     AS max_paid,
    count(*) FILTER (WHERE amount_received <= 0 OR amount_paid <= 0) AS non_positive_amounts,
    count(*) FILTER (WHERE receiving_currency = payment_currency
                       AND amount_received <> amount_paid)           AS same_ccy_amount_mismatch,
    count(*) FILTER (WHERE receiving_currency <> payment_currency)   AS cross_ccy_rows,
    count(*) FILTER (WHERE from_bank = to_bank AND from_account = to_account) AS self_transfers
FROM transactions;
