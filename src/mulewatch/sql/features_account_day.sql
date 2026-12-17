-- The Day 6 features: one row per wanted account-day D, from transfers of D and of the 2 days
-- before it. Definitions are in docs/feature_definition.md.
-- Leakage: "today" groups by the transfer's own day; "before" only ever moves a day FORWARD by
-- 1 or 2, so a row for D can receive D-1 and D-2 and never D+1.
-- Day 7 adds six columns at the end (matched amounts, bursts, bank size). "Strictly later" means a
-- later whole minute (timestamps are whole minutes); a receipt and a send in the same minute never
-- pair. Sends come from day D only; receipts from D-2 to D. A burst never leaves its own day.
-- Day 8 adds four network-shape columns (fan-in over 3 days, two-way partners, shared middles, cycles
-- of three). Window for day D: whole days D-2..D, never later than the end of D, self-transfers
-- left out. Every step of a path is in a strictly later whole minute than the step before it.
-- Reads no label, typology or hub tag. Needs registered tables wanted_account_days
-- (node_id, day), fx_rates (currency, usd) and bank_sizes (bank, size_bin).
WITH span AS (
    SELECT min(CAST(day AS DATE)) AS first_day, max(CAST(day AS DATE)) AS last_day FROM wanted_account_days
), tx AS (
    SELECT CAST(t.ts AS DATE) AS day, t.ts AS ts, f.node_id AS from_node, r.node_id AS to_node,
           t.from_bank, t.to_bank, t.payment_format,
           -- whole cents per transfer, so totals do not depend on the order of adding
           CAST(CASE WHEN x.usd IS NULL THEN error('no TRAIN rate for currency ' || t.payment_currency)
                     ELSE round(t.amount_paid * x.usd, 2) END AS DECIMAL(18, 2)) AS usd
    FROM transactions t
    JOIN span s ON t.ts >= s.first_day - 2 AND t.ts < s.last_day + 1
    JOIN accounts f ON f.bank = t.from_bank AND f.account = t.from_account
    JOIN accounts r ON r.bank = t.to_bank AND r.account = t.to_account
    LEFT JOIN fx_rates x ON x.currency = t.payment_currency
), ends AS (  -- each transfer seen from both accounts; a self-transfer once, with role 'self'
    SELECT day, from_node AS node_id, to_node AS partner, to_bank AS partner_bank, payment_format, usd,
           CASE WHEN from_node = to_node THEN 'self' ELSE 'out' END AS role, ts
    FROM tx
    UNION ALL
    SELECT day, to_node, from_node, from_bank, payment_format, usd, 'in', ts FROM tx WHERE from_node <> to_node
), today AS (
    SELECT node_id, day,
           count(*) FILTER (role = 'out') AS out_count,
           count(*) FILTER (role = 'in') AS in_count,
           count(*) FILTER (role = 'self') AS self_count,
           count(DISTINCT partner) FILTER (role <> 'self') AS partners,
           count(DISTINCT partner) FILTER (role = 'out') AS out_partners,
           count(DISTINCT partner) FILTER (role = 'in') AS in_partners,
           count(DISTINCT partner_bank) FILTER (role <> 'self') AS partner_banks,
           count(*) FILTER (payment_format = 'ACH' AND role <> 'in') AS ach_out,
           count(*) FILTER (payment_format = 'ACH' AND role = 'in') AS ach_in,
           count(*) FILTER (payment_format = 'ACH') / count(*) AS ach_share,
           count(*) FILTER (payment_format = 'Cheque') AS cheque_count,
           count(*) FILTER (payment_format = 'Credit Card') AS credit_card_count,
           count(*) FILTER (payment_format = 'Cash') AS cash_count,
           count(*) FILTER (payment_format = 'Wire') AS wire_count,
           count(*) FILTER (payment_format = 'Bitcoin') AS bitcoin_count,
           coalesce(sum(usd) FILTER (role = 'out'), 0)::DOUBLE AS usd_out,
           coalesce(sum(usd) FILTER (role = 'in'), 0)::DOUBLE AS usd_in,
           (max(usd) FILTER (role = 'out'))::DOUBLE AS max_usd_out,
           (max(usd) FILTER (role = 'in'))::DOUBLE AS max_usd_in,
           (max(usd) FILTER (role <> 'self' AND payment_format = 'ACH'))::DOUBLE AS max_usd_ach,
           count(*) FILTER (role <> 'self' AND payment_format = 'ACH') AS partner_ach
    FROM ends GROUP BY 1, 2
), before AS (
    SELECT node_id, day + back AS day, sum(out_count) AS prev_out_count, sum(in_count) AS prev_in_count,
           sum(partner_ach) AS prev_ach_count, sum(usd_out) AS prev_usd_out, sum(usd_in) AS prev_usd_in
    FROM today, (VALUES (1), (2)) v(back) GROUP BY 1, 2
), pairs AS (
    SELECT DISTINCT node_id, partner, day FROM ends WHERE role <> 'self'
), pairs_before AS (
    SELECT DISTINCT node_id, partner, day + back AS day FROM pairs, (VALUES (1), (2)) v(back)
), partners_before AS (
    SELECT node_id, day, count(*) AS prev_partners FROM pairs_before GROUP BY 1, 2
), fresh AS (
    SELECT p.node_id, p.day, count(*) AS new_partners
    FROM pairs p ANTI JOIN pairs_before b ON b.node_id = p.node_id AND b.partner = p.partner AND b.day = p.day
    GROUP BY 1, 2
), events AS (  -- partner transfers only, on a whole-minute clock
    SELECT node_id, day, role, usd, (epoch(ts) // 60)::BIGINT AS m FROM ends WHERE role <> 'self'
), busy AS (
    SELECT node_id, day,
           count(*) OVER (PARTITION BY node_id, day ORDER BY m RANGE BETWEEN 59 PRECEDING AND CURRENT ROW) AS in_hour,
           m - lag(m) OVER (PARTITION BY node_id, day ORDER BY m) AS gap
    FROM events
), bursts AS (
    SELECT node_id, day, max(in_hour) AS burst, median(gap) AS median_gap FROM busy GROUP BY 1, 2
), pairs_all AS (  -- every (earlier receipt, later send) of one account; exact, nothing sampled or capped
    SELECT s.node_id, s.day, s.m - r.m AS gap, r.day = s.day AS same_day,
           least(s.usd, r.usd)::DOUBLE / nullif(greatest(s.usd, r.usd)::DOUBLE, 0) AS match
    FROM events s
    JOIN events r ON r.node_id = s.node_id AND r.role = 'in' AND r.day BETWEEN s.day - 2 AND s.day AND r.m < s.m
    WHERE s.role = 'out' AND s.day >= (SELECT first_day FROM span)
), matches AS (  -- best = highest match; among equal matches the shortest gap
    SELECT node_id, day, max(match) FILTER (WHERE same_day) AS best_today,
           max(struct_pack(m := match, g := -gap)) AS best_3d
    FROM pairs_all WHERE match IS NOT NULL GROUP BY 1, 2
), edges AS (  -- partner transfers, one row each, on a whole-minute clock
    SELECT day, from_node AS src, to_node AS dst, (epoch(ts) // 60)::BIGINT AS m FROM tx WHERE from_node <> to_node
), wd AS (
    SELECT DISTINCT node_id, CAST(day AS DATE) AS d FROM wanted_account_days
), fan_in AS (  -- distinct senders to the account in D-2..D
    SELECT w.node_id, w.d AS day, count(DISTINCT e.src) AS n
    FROM wd w JOIN edges e ON e.dst = w.node_id AND e.day BETWEEN w.d - 2 AND w.d GROUP BY 1, 2
), two_way AS (  -- partners that both sent to and received from the account in D-2..D, in any order
    SELECT w.node_id, w.d AS day, count(DISTINCT i.src) AS n
    FROM wd w
    JOIN edges i ON i.dst = w.node_id AND i.day BETWEEN w.d - 2 AND w.d
    JOIN edges o ON o.src = w.node_id AND o.dst = i.src AND o.day BETWEEN w.d - 2 AND w.d
    GROUP BY 1, 2
), shared AS (  -- far account Z pays middle B, later B pays this account: most distinct middles for one Z
    SELECT node_id, day, max(middles) AS n FROM (
        SELECT w.node_id, w.d AS day, x.src AS far, count(DISTINCT y.src) AS middles
        FROM wd w
        JOIN edges y ON y.dst = w.node_id AND y.day BETWEEN w.d - 2 AND w.d
        JOIN edges x ON x.dst = y.src AND x.m < y.m AND x.day >= w.d - 2 AND x.src <> w.node_id
        GROUP BY 1, 2, 3) GROUP BY 1, 2
), cycles AS (  -- this account pays B, B pays C, C pays this account, each step later: distinct (B, C)
    SELECT w.node_id, w.d AS day, count(DISTINCT (x.dst, y.dst)) AS n
    FROM wd w
    JOIN edges x ON x.src = w.node_id AND x.day BETWEEN w.d - 2 AND w.d
    JOIN edges y ON y.src = x.dst AND y.m > x.m AND y.dst <> x.src AND y.day <= w.d
    JOIN edges z ON z.src = y.dst AND z.dst = x.src AND z.m > y.m AND z.day <= w.d
    GROUP BY 1, 2
), filled AS (  -- full: both days before exist in the data; otherwise history is left empty
    SELECT w.node_id AS wanted_node, w.day AS wanted_day, t.*,
           CAST(w.day AS DATE) - 2 >= CAST($data_start AS DATE) AS is_full,
           b.*  EXCLUDE (node_id, day), q.prev_partners, n.new_partners,
           mt.best_today AS bm_today, mt.best_3d.m AS bm_3d, -mt.best_3d.g AS bm_gap,
           bu.burst AS burst_raw, bu.median_gap AS median_gap_raw, bz.size_bin AS bank_bin,
           fi.n AS fan_in_raw, tw.n AS two_way_raw, sh.n AS shared_raw, cy.n AS cycles_raw
    FROM wanted_account_days w
    JOIN today t ON t.node_id = w.node_id AND t.day = CAST(w.day AS DATE)
    LEFT JOIN before b ON b.node_id = w.node_id AND b.day = CAST(w.day AS DATE)
    LEFT JOIN partners_before q ON q.node_id = w.node_id AND q.day = CAST(w.day AS DATE)
    LEFT JOIN fresh n ON n.node_id = w.node_id AND n.day = CAST(w.day AS DATE)
    LEFT JOIN matches mt ON mt.node_id = w.node_id AND mt.day = CAST(w.day AS DATE)
    LEFT JOIN bursts bu ON bu.node_id = w.node_id AND bu.day = CAST(w.day AS DATE)
    LEFT JOIN fan_in fi ON fi.node_id = w.node_id AND fi.day = CAST(w.day AS DATE)
    LEFT JOIN two_way tw ON tw.node_id = w.node_id AND tw.day = CAST(w.day AS DATE)
    LEFT JOIN shared sh ON sh.node_id = w.node_id AND sh.day = CAST(w.day AS DATE)
    LEFT JOIN cycles cy ON cy.node_id = w.node_id AND cy.day = CAST(w.day AS DATE)
    LEFT JOIN accounts ac ON ac.node_id = w.node_id
    LEFT JOIN bank_sizes bz ON bz.bank = ac.bank
)
SELECT wanted_node AS node_id, wanted_day AS day,
       out_count, in_count, self_count, partners, out_partners, in_partners, partner_banks,
       ach_out, ach_in, ach_share, cheque_count, credit_card_count, cash_count, wire_count, bitcoin_count,
       usd_out, usd_in, max_usd_out, max_usd_in, max_usd_ach,
       CASE WHEN out_count > 0 AND in_count > 0 THEN
            least(max_usd_out, max_usd_in) / nullif(greatest(max_usd_out, max_usd_in), 0) END AS max_match,
       CASE WHEN out_count > 0 AND in_count > 0 THEN
            least(usd_out, usd_in) / nullif(greatest(usd_out, usd_in), 0) END AS total_match,
       CASE WHEN is_full THEN coalesce(prev_out_count, 0) END AS prev_out_count,
       CASE WHEN is_full THEN coalesce(prev_in_count, 0) END AS prev_in_count,
       CASE WHEN is_full THEN coalesce(prev_partners, 0) END AS prev_partners,
       CASE WHEN is_full THEN coalesce(prev_ach_count, 0) END AS prev_ach_count,
       CASE WHEN is_full THEN coalesce(prev_usd_out, 0) END AS prev_usd_out,
       CASE WHEN is_full THEN coalesce(prev_usd_in, 0) END AS prev_usd_in,
       CASE WHEN is_full THEN coalesce(new_partners, 0) END AS new_partners,
       CASE WHEN is_full THEN coalesce(new_partners, 0) / nullif(partners, 0) END AS new_partner_share,
       bm_today AS best_match_today,
       CASE WHEN is_full THEN bm_3d END AS best_match_3d,
       CASE WHEN is_full THEN bm_gap END AS match_gap_minutes,
       coalesce(burst_raw, 0) AS max_in_60min,
       median_gap_raw AS median_gap_minutes,
       bank_bin AS bank_size_bin,
       CASE WHEN is_full THEN coalesce(fan_in_raw, 0) END AS in_partners_3d,
       CASE WHEN is_full THEN coalesce(two_way_raw, 0) END AS two_way_partners_3d,
       CASE WHEN is_full THEN coalesce(shared_raw, 0) END AS max_shared_middles_in,
       CASE WHEN is_full THEN coalesce(cycles_raw, 0) END AS cycles3_3d
FROM filled ORDER BY wanted_day, wanted_node;
