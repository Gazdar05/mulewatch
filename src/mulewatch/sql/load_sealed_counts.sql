-- The only facts about the sealed days that may be read before the opening (docs/hi_medium_recipe.md):
-- totals for the whole file. Never laundering per day.
SELECT count(*) AS transfers, sum(is_laundering)::BIGINT AS laundering,
       count(*) FILTER (ts >= CAST($end AS TIMESTAMP)) AS transfers_after_end,
       (sum(is_laundering) FILTER (ts >= CAST($end AS TIMESTAMP)))::BIGINT AS laundering_after_end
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
