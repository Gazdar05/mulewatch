# The 66 partner columns (release 2, step 5)

For an account on day D, these columns describe its **partners**: the accounts that paid it ("payer") and the accounts it paid ("payee") in the 3 days up to the end of day D. Code: `src/mulewatch/partners.py`, `src/mulewatch/sql/partner_columns.sql`. The meaning of names such as `ach_share` is in [feature_definition.md](feature_definition.md).

**What they never use** (each point has a test in `tests/test_folds.py`):

- No label, pattern tag or hub flag, neither the account's own nor a partner's: changing them all changes no value.
- No id: account ids only join the tables. Renaming every account changes no value.
- No later transfer: transfers after day D change nothing, and passing one in stops the build.
- No date. Each partner value looks at the partner's day D and the 2 days before, like the account's own columns.

**One thing to know.** The `activity` columns tell a model when a partner is extremely busy, which in this data means a hub. That is behaviour, not the hub flag, and a graph network sees it too. The group can be left out, and step 5 tests that.

| # | Column | Group | Meaning |
|---|---|---|---|
| 1 | `payer_link_count` | link | how many accounts that paid it, over 3 days |
| 2 | `payer_link_active_share` | link | share of the accounts that paid it that were active on day D |
| 3 | `payer_link_transfers` | link | average number of transfers per partner (accounts that paid it) |
| 4 | `payer_link_max_usd_ach` | link | largest single ACH transfer with the accounts that paid it, in dollars |
| 5 | `payer_link_ach_share` | link | average share of ACH among the transfers with each of the accounts that paid it |
| 6 | `payee_link_count` | link | how many accounts it paid, over 3 days |
| 7 | `payee_link_active_share` | link | share of the accounts it paid that were active on day D |
| 8 | `payee_link_transfers` | link | average number of transfers per partner (accounts it paid) |
| 9 | `payee_link_max_usd_ach` | link | largest single ACH transfer with the accounts it paid, in dollars |
| 10 | `payee_link_ach_share` | link | average share of ACH among the transfers with each of the accounts it paid |
| 11 | `payer_mean_out_count` | activity | average `out_count` among the accounts that paid it that were active on day D |
| 12 | `payer_max_out_count` | activity | largest `out_count` among the accounts that paid it that were active on day D |
| 13 | `payer_mean_in_count` | activity | average `in_count` among the accounts that paid it that were active on day D |
| 14 | `payer_max_in_count` | activity | largest `in_count` among the accounts that paid it that were active on day D |
| 15 | `payer_mean_out_partners` | activity | average `out_partners` among the accounts that paid it that were active on day D |
| 16 | `payer_max_out_partners` | activity | largest `out_partners` among the accounts that paid it that were active on day D |
| 17 | `payer_mean_in_partners` | activity | average `in_partners` among the accounts that paid it that were active on day D |
| 18 | `payer_max_in_partners` | activity | largest `in_partners` among the accounts that paid it that were active on day D |
| 19 | `payer_mean_in_partners_3d` | activity | average `in_partners_3d` among the accounts that paid it that were active on day D |
| 20 | `payer_max_in_partners_3d` | activity | largest `in_partners_3d` among the accounts that paid it that were active on day D |
| 21 | `payee_mean_out_count` | activity | average `out_count` among the accounts it paid that were active on day D |
| 22 | `payee_max_out_count` | activity | largest `out_count` among the accounts it paid that were active on day D |
| 23 | `payee_mean_in_count` | activity | average `in_count` among the accounts it paid that were active on day D |
| 24 | `payee_max_in_count` | activity | largest `in_count` among the accounts it paid that were active on day D |
| 25 | `payee_mean_out_partners` | activity | average `out_partners` among the accounts it paid that were active on day D |
| 26 | `payee_max_out_partners` | activity | largest `out_partners` among the accounts it paid that were active on day D |
| 27 | `payee_mean_in_partners` | activity | average `in_partners` among the accounts it paid that were active on day D |
| 28 | `payee_max_in_partners` | activity | largest `in_partners` among the accounts it paid that were active on day D |
| 29 | `payee_mean_in_partners_3d` | activity | average `in_partners_3d` among the accounts it paid that were active on day D |
| 30 | `payee_max_in_partners_3d` | activity | largest `in_partners_3d` among the accounts it paid that were active on day D |
| 31 | `payer_mean_ach_share` | ach | average `ach_share` among the accounts that paid it that were active on day D |
| 32 | `payer_max_ach_share` | ach | largest `ach_share` among the accounts that paid it that were active on day D |
| 33 | `payer_mean_ach_out` | ach | average `ach_out` among the accounts that paid it that were active on day D |
| 34 | `payer_max_ach_out` | ach | largest `ach_out` among the accounts that paid it that were active on day D |
| 35 | `payer_mean_ach_in` | ach | average `ach_in` among the accounts that paid it that were active on day D |
| 36 | `payer_max_ach_in` | ach | largest `ach_in` among the accounts that paid it that were active on day D |
| 37 | `payer_mean_max_usd_ach` | ach | average `max_usd_ach` among the accounts that paid it that were active on day D |
| 38 | `payer_max_max_usd_ach` | ach | largest `max_usd_ach` among the accounts that paid it that were active on day D |
| 39 | `payer_mean_prev_ach_count` | ach | average `prev_ach_count` among the accounts that paid it that were active on day D |
| 40 | `payer_max_prev_ach_count` | ach | largest `prev_ach_count` among the accounts that paid it that were active on day D |
| 41 | `payee_mean_ach_share` | ach | average `ach_share` among the accounts it paid that were active on day D |
| 42 | `payee_max_ach_share` | ach | largest `ach_share` among the accounts it paid that were active on day D |
| 43 | `payee_mean_ach_out` | ach | average `ach_out` among the accounts it paid that were active on day D |
| 44 | `payee_max_ach_out` | ach | largest `ach_out` among the accounts it paid that were active on day D |
| 45 | `payee_mean_ach_in` | ach | average `ach_in` among the accounts it paid that were active on day D |
| 46 | `payee_max_ach_in` | ach | largest `ach_in` among the accounts it paid that were active on day D |
| 47 | `payee_mean_max_usd_ach` | ach | average `max_usd_ach` among the accounts it paid that were active on day D |
| 48 | `payee_max_max_usd_ach` | ach | largest `max_usd_ach` among the accounts it paid that were active on day D |
| 49 | `payee_mean_prev_ach_count` | ach | average `prev_ach_count` among the accounts it paid that were active on day D |
| 50 | `payee_max_prev_ach_count` | ach | largest `prev_ach_count` among the accounts it paid that were active on day D |
| 51 | `payer_mean_usd_out` | money | average `usd_out` among the accounts that paid it that were active on day D |
| 52 | `payer_max_usd_out` | money | largest `usd_out` among the accounts that paid it that were active on day D |
| 53 | `payer_mean_usd_in` | money | average `usd_in` among the accounts that paid it that were active on day D |
| 54 | `payer_max_usd_in` | money | largest `usd_in` among the accounts that paid it that were active on day D |
| 55 | `payee_mean_usd_out` | money | average `usd_out` among the accounts it paid that were active on day D |
| 56 | `payee_max_usd_out` | money | largest `usd_out` among the accounts it paid that were active on day D |
| 57 | `payee_mean_usd_in` | money | average `usd_in` among the accounts it paid that were active on day D |
| 58 | `payee_max_usd_in` | money | largest `usd_in` among the accounts it paid that were active on day D |
| 59 | `payer_mean_new_partner_share` | habits | average `new_partner_share` among the accounts that paid it that were active on day D |
| 60 | `payer_max_new_partner_share` | habits | largest `new_partner_share` among the accounts that paid it that were active on day D |
| 61 | `payer_mean_best_match_3d` | habits | average `best_match_3d` among the accounts that paid it that were active on day D |
| 62 | `payer_max_best_match_3d` | habits | largest `best_match_3d` among the accounts that paid it that were active on day D |
| 63 | `payee_mean_new_partner_share` | habits | average `new_partner_share` among the accounts it paid that were active on day D |
| 64 | `payee_max_new_partner_share` | habits | largest `new_partner_share` among the accounts it paid that were active on day D |
| 65 | `payee_mean_best_match_3d` | habits | average `best_match_3d` among the accounts it paid that were active on day D |
| 66 | `payee_max_best_match_3d` | habits | largest `best_match_3d` among the accounts it paid that were active on day D |
