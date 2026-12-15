SELECT
    min(ts) AS min_ts,
    max(ts) AS max_ts,
    count(DISTINCT CAST(ts AS DATE)) AS distinct_days,
    date_diff('day', CAST(min(ts) AS DATE), CAST(max(ts) AS DATE)) + 1 AS calendar_days_spanned,
    count(DISTINCT ts) AS distinct_minutes
FROM transactions;
