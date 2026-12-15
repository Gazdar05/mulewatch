-- Load HI-Small_Trans.csv into one table. Column names are set explicitly because the
-- raw header has "Account" twice (sender and receiver). Order matches the raw header:
-- Timestamp, From Bank, Account, To Bank, Account, Amount Received, Receiving Currency,
-- Amount Paid, Payment Currency, Payment Format, Is Laundering.
-- Bank ids keep leading zeros, so they are VARCHAR. Types are strict: a bad value
-- makes the load fail instead of being silently skipped.
-- row_id is the 0-based position in the file (the CSV is not sorted by time).
CREATE OR REPLACE TABLE transactions AS
SELECT
    (row_number() OVER ())::BIGINT - 1 AS row_id,
    ts,
    from_bank,
    from_account,
    to_bank,
    to_account,
    amount_received,
    receiving_currency,
    amount_paid,
    payment_currency,
    payment_format,
    is_laundering
FROM read_csv(
    $csv_path,
    header = true,
    names = ['ts', 'from_bank', 'from_account', 'to_bank', 'to_account',
             'amount_received', 'receiving_currency', 'amount_paid',
             'payment_currency', 'payment_format', 'is_laundering'],
    types = {'ts': 'TIMESTAMP', 'from_bank': 'VARCHAR', 'from_account': 'VARCHAR',
             'to_bank': 'VARCHAR', 'to_account': 'VARCHAR',
             'amount_received': 'DOUBLE', 'receiving_currency': 'VARCHAR',
             'amount_paid': 'DOUBLE', 'payment_currency': 'VARCHAR',
             'payment_format': 'VARCHAR', 'is_laundering': 'TINYINT'},
    timestampformat = '%Y/%m/%d %H:%M',
    parallel = false
);
