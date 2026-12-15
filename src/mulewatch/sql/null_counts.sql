SELECT
    count(*) FILTER (WHERE ts IS NULL)                 AS ts,
    count(*) FILTER (WHERE from_bank IS NULL)          AS from_bank,
    count(*) FILTER (WHERE from_account IS NULL)       AS from_account,
    count(*) FILTER (WHERE to_bank IS NULL)            AS to_bank,
    count(*) FILTER (WHERE to_account IS NULL)         AS to_account,
    count(*) FILTER (WHERE amount_received IS NULL)    AS amount_received,
    count(*) FILTER (WHERE receiving_currency IS NULL) AS receiving_currency,
    count(*) FILTER (WHERE amount_paid IS NULL)        AS amount_paid,
    count(*) FILTER (WHERE payment_currency IS NULL)   AS payment_currency,
    count(*) FILTER (WHERE payment_format IS NULL)     AS payment_format,
    count(*) FILTER (WHERE is_laundering IS NULL)      AS is_laundering
FROM transactions;
