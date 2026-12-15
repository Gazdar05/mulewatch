-- Is the file sorted by time? Counts adjacent pairs (in file order) that go backwards.
WITH o AS (
    SELECT ts, lag(ts) OVER (ORDER BY row_id) AS prev_ts FROM transactions
)
SELECT count(*) FILTER (WHERE ts < prev_ts) AS backwards_steps,
       count(*) FILTER (WHERE prev_ts IS NOT NULL) AS adjacent_pairs
FROM o;
