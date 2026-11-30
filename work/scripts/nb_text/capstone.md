## @1
**Question:** of the pages ranking just outside Google's top 3 this month (average position 3-20, at least 100 impressions), which ones will average a top-3 position *next* month?

**Decision it supports:** where a content team spends its limited review time each month. The output is a ranked, reason-coded queue that a human works top-down. It isn't an automatic publisher and it isn't a traffic forecast.

## @2
- **Data:** FlyRank pseudonymized warehouse release v20260703, read from Parquet with DuckDB. Tables used: `fact_content_daily_performance` (78.8M daily rows, 2025-01-27 to 2026-06-30), `dim_clients` and `dim_content`.
- **Built:** 1.49M page-months, then 521,930 candidate page-months from 57 clients (451,660 with a known next-month outcome).
- **Excluded, and why:**
  - daily positions below 1 (4.8% of days with impressions had position 0, and 2.3% had a position between 0 and 1, which is impossible)
  - months before each client's GSC start, plus their partial first month
  - the query table (its window overlaps the label months)
  - export-day snapshot dates like update and optimization dates (they can postdate month M)
  - all IDs as features
- **Public-safe:** only pseudonymized IDs and aggregates appear anywhere. There are no client names, URLs, queries or titles.

The chart below is the most important data fact in the project: the share of pages averaging a top-3 position collapsed across the whole panel in spring 2026.

## @3
- **Label:** `label_top3_next` = 1 if the page's impression-weighted average position in month M+1 is 3 or better, with at least 50 impressions that month. It's an observed outcome, not a rule or a product flag.
- **Features (24):** month-M search behaviour (position, best day, volatility, share of days in the top 3, coverage, one- and two-month momentum, impressions, CTR), page metadata and client-month context. Everything is from month M or earlier.
- **Baseline:** `score = -(position - 3) + 1[improved 1+ spots] + 1[hit the top 3 on any day]`, with reason codes.
- **Models:** logistic regression and gradient-boosted trees. Hyperparameters were fixed on Oct-Dec 2025 and the selection rule (best development-month average precision) was set in advance.
- **Validation:** a rolling month-by-month split (train on months before M, test on M) for Jan-Apr 2026, a client-holdout variant, and one sealed month (May 2026 features, June outcome) opened once.
- **Leakage checks:** no label-derived or future columns, a shuffled-label test, a planted-leak test and a snapshot-field ablation, all passed (ML-09).
- **Reproducibility:** rows are sorted deterministically and seeds are fixed, so reruns give identical numbers.

## @4
**The honest table** (base rate shown on every row):

- **Development months (time split):** trees average precision 0.137 vs logistic regression 0.124 vs rule 0.101. Precision@10 is 0.275 for both models vs 0.175 for the rule.
- **Sealed month (time split):** the rule's top 50 held 20 breakthroughs (0.40), logistic regression's 18 (0.36) and the trees' 9 (0.18). Across the full ranking, the models were better: AP 0.139 for logistic regression and 0.122 for the trees, vs 0.107 for the rule.
- **Unseen clients:** the rule is about as good as the models, and its development AP is actually higher (0.112 vs 0.094 / 0.091).

Read together: **the models add real ranking signal over the whole candidate list, but a sharp rule is hard to beat in the top 10-50, and the models' edge doesn't transfer to new clients.**

## @5
- **No causal claim.** The data has no edit log and no experiment, so the queue can't say that working on a page *makes* it rise.
- **A panel-wide regime shift** in Mar-May 2026 drives most of the month-to-month swing. In April 2026 only 0.14% of candidates broke through and every method scored about zero.
- **The edge doesn't transfer to unseen clients**, and breakthroughs are concentrated (the top 5 clients hold 91% of them).
- **The hard cutoff at position 3** counts a low-volume page drifting from 3.05 to 2.95 as a "breakthrough". Some hits are noise around the line.
- **Nothing about Google's algorithm.** These are correlations in one pseudonymized panel of sites.

The range below shows how much precision@50 swings across the development months.

## @6
The live queue: the top 15 June 2026 candidates by the final model, predicting July 2026. Every one sits at an average position of about 3.0-3.7 and already hit the top 3 on some days, so the right action is "protect + polish": tighten the title and intro, add internal links, no big rewrites. The full playbook, with a per-client cap of 10, confidence labels, a human-review checklist, a no-go list and retrain triggers, is in `w07_action_playbook.ipynb`.

## @7
These figures (saved to `work/figures/`) are the ones the deployed paper embeds.

## @closing
## ML-12: demo outline, social post, employer summary

**5-minute demo outline**
1. *(0:00-0:40) The problem.* Thousands of pages sit just outside Google's top 3 and a team can review maybe 50 a month. Which 50?
2. *(0:40-1:40) The data and the label.* 79M daily rows turned into page-month snapshots, with the label taken from the *next* month. Show the two bugs I caught: impossible positions inflating the label, and non-deterministic row order.
3. *(1:40-2:40) Baseline vs models.* The "closest to top 3 + momentum" rule vs logistic regression vs gradient-boosted trees, on a rolling time split.
4. *(2:40-3:40) The honesty part.* A random split inflates AP 2.7x. Then the sealed month (the rule wins the top 50), the client holdout (no transfer) and the spring 2026 regime shift.
5. *(3:40-4:40) The output.* The July queue with reason codes, the per-client cap, confidence labels and the no-go list.
6. *(4:40-5:00) What I'd do next.* Re-test logistic regression on the next untouched month, and add a multi-month validation that scores both AP and P@50.

**Social-post cut**
> Spent my FlyRank ML internship asking: which pages will break into Google's top 3 next month? I built 520k page-month snapshots from 79M rows of search data and compared a simple rule with two ML models on a rolling time split. The models ranked the full list better, but a sharp rule held its own in the top 50 and on sites the models had never seen. My favourite lesson: a random train/test split made the model look 2.7x better than it really was. Write-up and code in my repo.

**3-sentence employer-facing summary**
I built an ML pipeline in Python and SQL (DuckDB) over 79M rows of daily search data to rank which pages are likely to break into Google's top 3 the following month, and benchmarked logistic regression and gradient-boosted trees against a rule-based baseline on time-aware and client-grouped splits with a sealed test month. Along the way I found and fixed two data issues (impossible position values that inflated the label, and non-deterministic row ordering) and showed that a naive random split overstated performance 2.7x. The deliverable is a reason-coded, per-client-capped review queue with confidence labels, monitoring triggers and an honest write-up of where it beats the baseline and where it doesn't.
