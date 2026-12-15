-- Every laundering row, with the raw columns in file order (used to match the patterns file).
SELECT ts, from_bank, from_account, to_bank, to_account, amount_received,
       receiving_currency, amount_paid, payment_currency, payment_format, is_laundering
FROM transactions WHERE is_laundering = 1 ORDER BY ts, row_id;
