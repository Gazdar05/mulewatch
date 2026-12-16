-- The Day 6 features: one row per wanted account-day D, from transfers of D and of the 2 days
-- before it. Definitions are in docs/feature_definition.md.
-- Leakage: "today" groups by the transfer's own day; "before" only ever moves a day FORWARD by
-- 1 or 2, so a row for D can receive D-1 and D-2 and never D+1.
-- Reads no label, typology or hub tag. Needs registered tables wanted_account_days
-- (node_id, day) and fx_rates (currency, usd).
WITH span AS (
    SELECT min(CAST(day AS DATE)) AS first_day, max(CAST(day AS DATE)) AS last_day FROM wanted_account_days
), tx AS (
    SELECT CAST(t.ts AS DATE) AS day, f.node_id AS from_node, r.node_id AS to_node,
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
           CASE WHEN from_node = to_node THEN 'self' ELSE 'out' END AS role
    FROM tx
    UNION ALL
    SELECT day, to_node, from_node, from_bank, payment_format, usd, 'in' FROM tx WHERE from_node <> to_node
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
), filled AS (  -- full: both days before exist in the data; otherwise history is left empty
    SELECT w.node_id AS wanted_node, w.day AS wanted_day, t.*,
           CAST(w.day AS DATE) - 2 >= CAST($data_start AS DATE) AS is_full,
           b.*  EXCLUDE (node_id, day), q.prev_partners, n.new_partners
    FROM wanted_account_days w
    JOIN today t ON t.node_id = w.node_id AND t.day = CAST(w.day AS DATE)
    LEFT JOIN before b ON b.node_id = w.node_id AND b.day = CAST(w.day AS DATE)
    LEFT JOIN partners_before q ON q.node_id = w.node_id AND q.day = CAST(w.day AS DATE)
    LEFT JOIN fresh n ON n.node_id = w.node_id AND n.day = CAST(w.day AS DATE)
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
       CASE WHEN is_full THEN coalesce(new_partners, 0) / nullif(partners, 0) END AS new_partner_share
FROM filled ORDER BY wanted_day, wanted_node;
