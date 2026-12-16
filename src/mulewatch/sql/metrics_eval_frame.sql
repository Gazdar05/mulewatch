-- The truth for one part: its account-days with the label and the REPORTING tags that the
-- breakdowns need. Only metrics.py reads this; no scorer may use it as an input.
-- Needs a registered table wanted_account_days (node_id, day), from splits.load_split.
-- listed: the positive touches a listed laundering attempt. continuing: that attempt began
-- before the first day of the part.
SELECT w.node_id, w.day, l.label, a.is_hub,
       l.touches_listed = 1 AS listed,
       coalesce(o.continuing, false) AS continuing
FROM wanted_account_days w
JOIN account_day_labels l ON l.node_id = w.node_id AND l.day = CAST(w.day AS DATE)
JOIN accounts a ON a.node_id = w.node_id
LEFT JOIN split_positive_overlap o ON o.node_id = w.node_id AND o.day = CAST(w.day AS DATE)
ORDER BY w.day, w.node_id;
