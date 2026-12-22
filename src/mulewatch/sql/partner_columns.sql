-- Release 2, step 5: 66 columns about an account's PARTNERS, for one scored day D (docs/partner_columns.md).
-- "payer" = an account that sent it money in the window; "payee" = an account it sent money to.
-- Inputs: window_edges (src, dst, t, usd, payment_format): transfers from 00:00 on D-2 to 23:59 on D only
-- (partners.build checks the times), and day_rows: the partner's own columns of day D, which look at D and the
-- 2 days before. A partner with no transfer on day D has no row there and is left out of mean and max.
-- Self-transfers are not partners. Never read here: labels, pattern tags, the hub flag, bank ids. Account
-- ids only join tables and are never a column a model sees.
WITH edges AS (
    SELECT src, dst, usd, payment_format = 'ACH' AS ach FROM window_edges WHERE src <> dst
), payer AS (  -- one row per (account, the account that paid it)
    SELECT dst AS node_id, src AS partner, count(*) AS transfers, avg(ach::INT) AS ach_share,
           max(usd) FILTER (ach) AS max_usd_ach
    FROM edges GROUP BY 1, 2
), payee AS (
    SELECT src AS node_id, dst AS partner, count(*) AS transfers, avg(ach::INT) AS ach_share,
           max(usd) FILTER (ach) AS max_usd_ach
    FROM edges GROUP BY 1, 2
), payer_side AS (
    SELECT p.node_id,
       count(*) AS payer_link_count, count(d.node_id) / count(*) AS payer_link_active_share,
       avg(p.transfers) AS payer_link_transfers, max(p.max_usd_ach) AS payer_link_max_usd_ach,
       avg(p.ach_share) AS payer_link_ach_share,
       avg(d.out_count) AS payer_mean_out_count, max(d.out_count) AS payer_max_out_count,
       avg(d.in_count) AS payer_mean_in_count, max(d.in_count) AS payer_max_in_count,
       avg(d.out_partners) AS payer_mean_out_partners, max(d.out_partners) AS payer_max_out_partners,
       avg(d.in_partners) AS payer_mean_in_partners, max(d.in_partners) AS payer_max_in_partners,
       avg(d.in_partners_3d) AS payer_mean_in_partners_3d, max(d.in_partners_3d) AS payer_max_in_partners_3d,
       avg(d.ach_share) AS payer_mean_ach_share, max(d.ach_share) AS payer_max_ach_share,
       avg(d.ach_out) AS payer_mean_ach_out, max(d.ach_out) AS payer_max_ach_out,
       avg(d.ach_in) AS payer_mean_ach_in, max(d.ach_in) AS payer_max_ach_in,
       avg(d.max_usd_ach) AS payer_mean_max_usd_ach, max(d.max_usd_ach) AS payer_max_max_usd_ach,
       avg(d.prev_ach_count) AS payer_mean_prev_ach_count, max(d.prev_ach_count) AS payer_max_prev_ach_count,
       avg(d.usd_out) AS payer_mean_usd_out, max(d.usd_out) AS payer_max_usd_out,
       avg(d.usd_in) AS payer_mean_usd_in, max(d.usd_in) AS payer_max_usd_in,
       avg(d.new_partner_share) AS payer_mean_new_partner_share, max(d.new_partner_share) AS payer_max_new_partner_share,
       avg(d.best_match_3d) AS payer_mean_best_match_3d, max(d.best_match_3d) AS payer_max_best_match_3d
    FROM payer p LEFT JOIN day_rows d ON d.node_id = p.partner GROUP BY 1
), payee_side AS (
    SELECT p.node_id,
       count(*) AS payee_link_count, count(d.node_id) / count(*) AS payee_link_active_share,
       avg(p.transfers) AS payee_link_transfers, max(p.max_usd_ach) AS payee_link_max_usd_ach,
       avg(p.ach_share) AS payee_link_ach_share,
       avg(d.out_count) AS payee_mean_out_count, max(d.out_count) AS payee_max_out_count,
       avg(d.in_count) AS payee_mean_in_count, max(d.in_count) AS payee_max_in_count,
       avg(d.out_partners) AS payee_mean_out_partners, max(d.out_partners) AS payee_max_out_partners,
       avg(d.in_partners) AS payee_mean_in_partners, max(d.in_partners) AS payee_max_in_partners,
       avg(d.in_partners_3d) AS payee_mean_in_partners_3d, max(d.in_partners_3d) AS payee_max_in_partners_3d,
       avg(d.ach_share) AS payee_mean_ach_share, max(d.ach_share) AS payee_max_ach_share,
       avg(d.ach_out) AS payee_mean_ach_out, max(d.ach_out) AS payee_max_ach_out,
       avg(d.ach_in) AS payee_mean_ach_in, max(d.ach_in) AS payee_max_ach_in,
       avg(d.max_usd_ach) AS payee_mean_max_usd_ach, max(d.max_usd_ach) AS payee_max_max_usd_ach,
       avg(d.prev_ach_count) AS payee_mean_prev_ach_count, max(d.prev_ach_count) AS payee_max_prev_ach_count,
       avg(d.usd_out) AS payee_mean_usd_out, max(d.usd_out) AS payee_max_usd_out,
       avg(d.usd_in) AS payee_mean_usd_in, max(d.usd_in) AS payee_max_usd_in,
       avg(d.new_partner_share) AS payee_mean_new_partner_share, max(d.new_partner_share) AS payee_max_new_partner_share,
       avg(d.best_match_3d) AS payee_mean_best_match_3d, max(d.best_match_3d) AS payee_max_best_match_3d
    FROM payee p LEFT JOIN day_rows d ON d.node_id = p.partner GROUP BY 1
)
SELECT coalesce(a.node_id, b.node_id) AS node_id, a.* EXCLUDE (node_id), b.* EXCLUDE (node_id)
FROM payer_side a FULL JOIN payee_side b ON a.node_id = b.node_id
ORDER BY 1;
