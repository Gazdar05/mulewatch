-- The laundering flag of the days being opened, and nothing from any other day. ts and amount_paid come along only to
-- prove that row_id (the position in the file, as in load_sealed.sql) points at the same transfer.
CREATE OR REPLACE TEMP TABLE opened_rows AS
SELECT row_id, ts, amount_paid, is_laundering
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
WHERE ts >= CAST($first AS TIMESTAMP) AND ts < CAST($end AS TIMESTAMP);
