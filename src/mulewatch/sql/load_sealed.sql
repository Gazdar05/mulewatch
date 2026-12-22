-- Load a raw Trans.csv with the test labels SEALED: is_laundering is empty from $sealed_from on, so nothing that
-- reads this database can see them. Rows from $end on are left out (load_sealed_counts counts them).
-- Same columns, types and row_id (position in the file) as load_transactions.sql. Strict: a bad value stops the load.
CREATE OR REPLACE TABLE transactions AS
SELECT row_id, ts, from_bank, from_account, to_bank, to_account, amount_received, receiving_currency,
       amount_paid, payment_currency, payment_format,
       CASE WHEN ts < CAST($sealed_from AS TIMESTAMP) THEN is_laundering END AS is_laundering
FROM (SELECT (row_number() OVER ())::BIGINT - 1 AS row_id, * FROM read_csv(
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
      ))
WHERE ts < CAST($end AS TIMESTAMP);
