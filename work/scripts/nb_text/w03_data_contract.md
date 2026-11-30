## @1
**One row = one page in one month (page-month).** Features use month M and earlier. The label uses only month M+1.

- **Source:** `fact_content_daily_performance`, verified below at 78,835,655 daily rows from 2025-01-27 to 2026-06-30, covering 70 clients and 427,292 pages. Joined with `dim_clients` (history start dates) and `dim_content` (page metadata).
- **Monthly table (`page_month`):** 1,487,681 page-months from 66 clients with GSC history. Monthly position is impression-weighted, using only days with impressions. For each client I drop every month before `gsc_data_start` *and* the first (partial) GSC month, so "tracking hadn't started yet" never reads as "no traffic".
- **Valid positions only:** daily positions below 1 (0 = no data) are left out of every position average. See check 3b.
- **Candidates:** page-months with average position worse than 3 and no worse than 20, with at least 100 impressions in M.
- **Windows:** feature months run Feb 2025 to Jun 2026. Labels exist for Feb 2025 to May 2026 (outcome months Mar 2025 to Jun 2026). June 2026 rows are the live scoring month.

## @2
Every column I touch is sorted below. The short version:

- **Features (24):** month-M search behaviour (position, best day, volatility, share of days in the top 3, momentum vs last month, impressions, CTR), page metadata (age, type, intent, keyword demand, word count) and client-month context (how many of the client's pages sit in the top 3 that month).
- **Label:** `label_top3_next`, computed only from `pos_next` / `imps_next` (month M+1).
- **Context only:** the pseudonymized client / content IDs and the month. They're used for joins and splits, never as features.
- **Excluded, with reasons:** update/optimization dates (export-day snapshots that can postdate M, so they'd leak the future), backlinks (also a moving snapshot), AI sessions (too sparse), the query table (its fixed 90-day window overlaps the label months), and provider/model metadata (not a page signal).

## @3
Each claim gets a query. What came back:

1. **The daily fact is *not* perfectly unique on (date, client, content).** The probe found 6,390 duplicate keys out of 78.8M rows (0.008%). Their impressions get counted twice in monthly sums. That's too small to change any monthly position or label in a meaningful way, so I'm documenting it as a known limit rather than silently fixing it.
2. `page_month` is clean, with 0 duplicate (page, month) rows.
3. **`gsc_data_available` really is three-valued:** 28.97M TRUE, 49.77M FALSE, 98k NULL. The panel filters with `IS TRUE`, so NULL rows aren't quietly mixed in.
   **3b. The biggest catch in this contract: impossible positions.** Of the 28.97M days with impressions, **1,393,857 (4.8%) have `avg_position = 0`** (no position data) and **652,690 (2.3%) sit between 0 and 1**, which can't happen since rank 1 is the best. My first version of the panel averaged these in, which dragged monthly positions toward "rank 0" and created fake breakthroughs: the base rate fell from 3.4% to 2.75% once they were excluded. Position averages now only use days with a position of at least 1, the same lesson as the starter CSV's `avg_position = 0` gotcha.
4. `gsc_sum_position` matches `avg_position x impressions` (correlation 1.0), which confirms that impression-weighting the daily average position is valid.
5. **Unbalanced panel:** clients have between 1 and 17 usable months (median 4.5). That's why every split in this project is by month, not by a single global date.
6. **Window alignment:** 0 rows where the label month isn't strictly after the feature month.
7. **Missing values:** `engaged_rate` 57% (no GA4, or before GA4 started), `pos_delta_2` 31% and `pos_delta_1` / `imps_growth` 15% (no earlier month), `word_count` 26%. Models get missing-value flags rather than a blind `fillna(0)`.

## @4
What this data can't tell me:

- **There's a regime shift.** Measured below, the share of pages (50+ impressions) averaging a top-3 position held around 9-10% from Oct 2025 to Feb 2026, then fell to 6.8% in March, 2.9% in April and 0.6% in May, before recovering to 2.0% in June. The median position went from about 6.4 to 15.0. It hits every client at once, so it's a panel-wide change (an algorithm update or a change in how GSC reports), not a data bug for one site. Any model trained before it is being tested on a different world.
- **Breakthroughs are concentrated.** The top 5 clients hold 91% of them, which is why results are also checked with whole clients held out.
- **GA4 engagement is missing for 56-57% of candidate rows**, so it can only be a weak, optional signal.
- **`dim_content` holds export-day values** (word count, search volume, content type). They're mostly static, but not guaranteed to be what the page looked like in month M. ML-09 checks whether the model depends on them.
- **There's no edit log, SERP-feature data or competitor data.** The data can say *that* a page moved, never *why*. Nothing here supports a causal claim.
