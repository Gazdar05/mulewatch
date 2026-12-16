-- Every laundering row with its row_id and the 11 raw columns, so the typology from the
-- patterns file can be attached by matching all 11 columns (see patterns.tag_laundering).
SELECT row_id, ts, from_bank, from_account, to_bank, to_account, amount_received,
       receiving_currency, amount_paid, payment_currency, payment_format, is_laundering
FROM transactions WHERE is_laundering = 1 ORDER BY ts, row_id;
