---
title: Which pages break into Google's top 3 next month?
subtitle: A leakage-checked, time-aware ranking study on 79 million rows of search data
author: Kavin Sritharan
affiliation: McMaster University · FlyRank ML Internship (Applied Search Intelligence track)
date: November 30, 2026
repo: https://github.com/kavinsrith/flyrank-ml-track
---

## Abstract

Content teams have far more pages sitting just outside Google's top 3 than they can review, so this study asks which of those pages will average a top-3 position the following month. Using the FlyRank pseudonymized warehouse (78.8 million daily search rows, February 2025 to June 2026), I built 521,930 page-month snapshots of pages ranking at positions 3-20, labeled by an outcome observed one month later (base rate 2.75%). I compared a transparent "closest to the top 3, plus momentum" rule against logistic regression and gradient-boosted trees under a rolling month-by-month split, a client holdout and one sealed month, after auditing the features for leakage. The models ranked the full candidate list better than the rule on development months (average precision 0.137 vs 0.101) and on the sealed month (0.139 vs 0.107), but the rule found more breakthroughs in its top 50 on the sealed month and was about as good on clients the models had never seen. The output is a monthly, reason-coded review queue for human editors: decision support, not a ranking forecast and not evidence that edits cause movement.

## 1. Introduction

Picture a content lead on a Monday morning. Their sites have roughly 70,000 pages ranking somewhere between positions 3 and 20, and the team has time to look at maybe 50 this month. Pages in the top 3 collect most of the clicks, so the most valuable question isn't "which pages are bad?" but **"which near-miss pages are most likely to tip into the top 3 next month, and so deserve a look first?"**

The obvious approach is a rule: sort by how close each page already is to position 3. It's a strong starting point, but it ignores how a page got there. At positions 4-5, pages that already hit the top 3 on at least one day of the month broke through 5.6% of the time the next month, against 1.3% for pages that never did. Clients also differ a lot (0% to 6.3% breakthrough rates). This study tests whether a learned ranking that weighs those signals together does better than the rule, and, just as importantly, under which conditions it doesn't.

**Contributions.**

- A leakage-safe page-month panel built from the FlyRank warehouse, with two data-quality issues found and fixed along the way (§2).
- A comparison of a rule baseline, logistic regression and gradient-boosted trees under three validation designs, including a sealed month (§3-4).
- A reason-coded, per-client-capped review queue with confidence labels and monitoring triggers (§6).

## 2. Data

**Source.** FlyRank pseudonymized warehouse release `v20260703` [@flyrank_release], read as Parquet with DuckDB [@duckdb]. I used three tables: `fact_content_daily_performance` (78,835,655 daily rows, 2025-01-27 to 2026-06-30, 70 clients, 427,292 pages), `dim_clients` (per-client tracking start dates) and `dim_content` (page metadata).

**Construction.** I aggregated the daily rows into 1,487,681 page-months, using an impression-weighted average position. A *candidate* is a page-month with an average position worse than 3 and no worse than 20, and at least 100 impressions. That gives **521,930 candidates from 57 clients**: 451,660 with a known next-month outcome, plus 70,270 from June 2026, the live scoring month.

**Exclusions, and why.**

| Excluded | Reason |
|---|---|
| Daily positions below 1 | 0 means "no data", and values between 0 and 1 are impossible (rank 1 is the best). |
| Months before each client's GSC start, and the first partial month | "Not tracked yet" must not read as "no traffic". |
| `fact_content_query_90d` | Its fixed 90-day window overlaps the label months. |
| Update and optimization dates in `dim_content` | They're export-day values that can postdate the prediction month. |
| AI-referral sessions | Too sparse for this question (30k of 78.8M rows). |
| Client and content IDs as features | Pseudonyms, used only for joins and grouped splits. |

Table: Table 1. What I left out of the feature set, and why.

**Two data-quality issues found and fixed.**

1. *Impossible positions.* Of 28.97 million days with impressions, 1,393,857 (4.8%) report position 0 and 652,690 (2.3%) report a position between 0 and 1. My first version averaged these in, which dragged monthly positions toward "rank 0" and created false breakthroughs. Excluding them moved the base rate from 3.4% to 2.75%.
2. *Non-deterministic row order.* DuckDB doesn't guarantee row order, so client draws and score ties changed between runs. The panel is now sorted on a unique key, and reruns give identical numbers.

**A panel-wide regime shift.** The most important fact about this data is Figure 1. Across every client at once, the share of pages averaging a top-3 position fell from 9-10% to 0.6% in May 2026, then partly recovered. That's consistent with a search-engine update or a change in how Search Console reports, and it shapes every result below.

![Figure 1. Share of pages (50+ impressions) averaging a top-3 position, by month. The collapse in spring 2026 hits all clients at once.](img/panel_top3_share.png)

**Public safety.** Only pseudonymized IDs and aggregates appear in this work. There are no client names, domains, URLs, queries or titles.

## 3. Methodology

### 3.1 Label

For a candidate page in month *M*, `label_top3_next = 1` if its impression-weighted average position in month *M+1* is 3 or better **and** it has at least 50 impressions in *M+1*. The label is an outcome observed after the prediction point, not a product rule or flag, and not the same-window `trend_direction` bucket. Pages with no data in *M+1* (0.9%) count as 0.

### 3.2 Features

There are 24 features, all computed from month *M* or earlier:

- **Search behaviour:** average position, best-day position, daily volatility, share of days in the top 3, coverage (share of days with a valid position), one- and two-month position change, impressions and their growth, CTR.
- **Page metadata:** content age, keyword demand, competition, CPC, word count, keyword length, content type, intent.
- **Engagement and client context:** GA4 engaged rate (where available), the client's share of pages in the top 3 that month, the client's median position.

### 3.3 Baseline

A rule an experienced SEO person might use, with reason codes (`close_to_top3`, `touched_top3_this_month`, `position_improving`, `impressions_rising`):

`score = -(position - 3) + 1[improved 1+ spots vs last month] + 1[hit the top 3 on any day this month]`

### 3.4 Models

- **Logistic regression:** median imputation with missing-value flags, standardization, balanced class weights, C = 0.5.
- **Gradient-boosted trees:** scikit-learn's `HistGradientBoostingClassifier` [@sklearn], a LightGBM-style histogram learner [@lightgbm], with 300 trees, learning rate 0.05, 31 leaves and at least 200 rows per leaf.

Hyperparameters were fixed on three *earlier* months (Oct-Dec 2025). The selection rule (highest mean average precision on the development months) was set before looking at those months.

### 3.5 Validation design

- **Rolling-origin split by month** [@tashman2000]. For each test month *M*, the model trains only on months before *M*, whose outcomes are known by the end of *M*. Development months: Jan-Apr 2026.
- **Client holdout.** Within each fold, about 30% of clients are removed from training and only they are scored, to test transfer to unseen sites.
- **Sealed month.** May 2026 features with June 2026 outcomes, opened once after the model choice.

**Metrics.** Precision@10 and precision@50 inside each month, matching a reviewer's capacity, plus average precision and AUC across the whole list. With positives this rare, precision-based metrics are more informative than accuracy or ROC alone [@saito2015], so every table also shows the base rate.

### 3.6 Leakage checks

Following standard leakage-detection practice [@kaufman2012], four checks, all passed:

1. No label-derived or future columns in the feature matrix.
2. Shuffled labels drop average precision to the base rate (0.010 vs 0.075).
3. A *planted* leak (next month's position) jumps average precision to 0.991, which shows the audit would catch a real one.
4. Dropping every export-day metadata field barely moves average precision (0.072).

## 4. Results

### 4.1 Development months

| Method | Precision@10 | Precision@50 | Avg. precision | AUC |
|---|---|---|---|---|
| Rule baseline | 0.175 | 0.160 | 0.101 | 0.853 |
| Logistic regression | **0.275** | **0.270** | 0.124 | 0.873 |
| Gradient-boosted trees | **0.275** | 0.250 | **0.137** | **0.877** |

Table: Table 2. Mean over four development months (Jan-Apr 2026), rolling time split. Base rate 2.2%.

Both models beat the rule on every metric. Their precision@10 is about 1.6x the rule's, and the trees order the full list best. The month-to-month spread is large, though: every method scores about zero in April 2026, when only 103 of 72,734 candidates broke through (Figure 2).

![Figure 2. Precision@50 per development month for the rule, logistic regression and gradient-boosted trees.](img/p50_by_month.png)

### 4.2 The validation design changes the answer

The same tree model scores average precision **0.365** under a random 80/20 split of page-months, **0.137** under the rolling time split and **0.094** on unseen clients (Figure 3). The random split mixes months and clients across train and test, so the model is graded on a world it has partly seen. That inflates the headline 2.7x.

![Figure 3. Average precision of the same gradient-boosted model under three validation designs. Only the two right-hand bars are honest estimates.](img/split_inflation.png)

### 4.3 The sealed month

On the sealed month (base rate 1.6%), **the rule's top 50 held 20 breakthroughs, logistic regression's 18 and the trees' 9.** Across the full ranking the models were still better: average precision 0.139 (logistic regression) and 0.122 (trees) vs 0.107 for the rule (Figure 4). June was a recovery month after May's collapse, and pages sitting right at position 3 bounced back, which is exactly what the rule favours.

![Figure 4. Sealed month: precision@50 (left) and average precision (right). The dashed line is the base rate.](img/sealed_month.png)

### 4.4 Unseen clients and interpretation

On held-out clients the rule's development-month average precision (0.112) is slightly *higher* than the trees' (0.094) and logistic regression's (0.091). Part of what the models learn is client-specific.

Permutation importance on a development month puts average position first, then **coverage**, **share of days already in the top 3**, **impressions** and **two-month momentum**. Pages that show up every day, already spend part of the month in the top 3, and have real volume are the likeliest to tip over. Near the very top of the list, though, hits and misses sit at the same average position (3.11 vs 3.12), so whether a page crosses line 3 is partly noise.

## 5. Limitations & honest framing

- **Decision support, not causation.** The data has no edit log and no experiment. The queue says where to look first. It doesn't say that working on a page makes it rise.
- **Mixed result at the top.** The models rank the whole list better, but a sharp rule is hard to beat in the top 10-50, and it won outright on the sealed month.
- **No transfer to new clients.** On unseen sites, the rule is about as good.
- **Regime dependence.** A panel-wide shift (Figure 1) drives most of the month-to-month swing, and no ranking finds breakthroughs that don't happen.
- **A hard cutoff at position 3.** A low-volume page drifting from 3.05 to 2.95 counts as a breakthrough, so some "hits" are noise.
- **Model choice.** The trees were chosen by the pre-registered rule. Logistic regression did better on the sealed month, but switching after seeing the test month would turn it into a tuning month. It's the first thing to re-test on the next untouched month.
- **Scope.** These are associations in one pseudonymized panel of sites, not statements about how Google's algorithm works.

## 6. Ranked recommendations

For July 2026, the final model scores all 70,270 June candidates. The playbook then:

1. **Caps each client at 10 pages.** Uncapped, the top 50 came from just 3 clients. Capped, it covers 11.
2. **Labels confidence honestly.** Of the top 50, 4 are high, 17 medium and 29 low. The label drops a level for low volume or a volatile position.
3. **Suggests a light touch.** 47 of the top 50 are pages already averaging position 3.0-3.7 that hit the top 3 on some days. The recommended action is **protect + polish**: tighten the title and intro, add internal links from strong pages, no big rewrites.

![Figure 5. Reason codes behind the top 50 of the July 2026 queue.](img/reason_codes_top50.png)

**How an editor uses it.** Work the list from the top. For each page: check the live results for its main query (is the top 3 winnable?), check for a competing page on the same site, skip anything edited in the last month, and treat the 28 rows flagged for low volume or volatility with extra caution.

**Never automate:** publishing rewrites or redirects from the score, pruning pages because they *missed* the queue, or treating the probability as a traffic forecast.

**Monitoring.** Retrain monthly. Fall back to the rule if precision@50 trails it for two straight months. Flag the queue as low confidence when the panel-wide top-3 share moves by more than about a third in a month. In the backtest, the model led the rule in 6 of 8 months (Figure 6).

![Figure 6. Monthly precision@50 of the model and the rule against the base rate, October 2025 to May 2026.](img/monthly_precision.png)

## 7. Reproducibility

Everything reruns from the repository: **[github.com/kavinsrith/flyrank-ml-track](https://github.com/kavinsrith/flyrank-ml-track)**.

1. Request access to `FlyRank/internship-warehouse` on Hugging Face and add a read token to Colab Secrets as `HF_TOKEN`.
2. Open any notebook below with its Colab badge and run all. The setup cell clones the repo, downloads the release once (about 1.2 GB) and builds the panel with [`work/scripts/panel.py`](https://github.com/kavinsrith/flyrank-ml-track/blob/main/work/scripts/panel.py).

| Notebook | What it contains |
|---|---|
| [w02_ml_task_framing](https://github.com/kavinsrith/flyrank-ml-track/blob/main/work/notebooks/w02_ml_task_framing.ipynb) | Task type, label, metric, why ML |
| [w03_data_contract](https://github.com/kavinsrith/flyrank-ml-track/blob/main/work/notebooks/w03_data_contract.ipynb) | Grain, windows, verification queries, data issues |
| [w04_baseline_score](https://github.com/kavinsrith/flyrank-ml-track/blob/main/work/notebooks/w04_baseline_score.ipynb) | Rule baseline, top-20 review |
| [w05_model](https://github.com/kavinsrith/flyrank-ml-track/blob/main/work/notebooks/w05_model.ipynb) | Models vs baseline, importance, errors |
| [w06_validation_audit](https://github.com/kavinsrith/flyrank-ml-track/blob/main/work/notebooks/w06_validation_audit.ipynb) | Split comparison, sealed month, leakage audit |
| [w07_action_playbook](https://github.com/kavinsrith/flyrank-ml-track/blob/main/work/notebooks/w07_action_playbook.ipynb) | Queue, human review, monitoring |
| [capstone](https://github.com/kavinsrith/flyrank-ml-track/blob/main/work/notebooks/capstone.ipynb) | Paper results and figures, end to end |

Table: Table 3. Notebooks, in the order they run.

**Seeds and receipts.** `random_state=42` throughout, with deterministic row order. The sealed-month frame is built in `w06_validation_audit` §2. Its metrics are committed in [`work/outputs/validation_metrics.json`](https://github.com/kavinsrith/flyrank-ml-track/blob/main/work/outputs/validation_metrics.json), and Figures 3-4 are drawn directly from that file by `work/scripts/make_paper_figures.py`. This page is generated from `work/capstone_report.md` by `work/scripts/build_paper.py`.

## 8. Acknowledgments & data credit

[Built on the FlyRank ML Internship dataset](https://flyrank.ai), pseudonymized warehouse release `v20260703`. All identifiers are pseudonymized, and no client-identifying information appears in this work. Thanks to the FlyRank team for the starter pipeline, the data dictionary and their March 2026 research paper [@flyrank_paper], whose methodology I reviewed in `w06_validation_audit` §1.

## Appendix A. Model card

Following Mitchell et al. [@mitchell2019]:

| Field | Entry |
|---|---|
| Model | Gradient-boosted trees (`HistGradientBoostingClassifier`), version of Nov 30, 2026 |
| Intended use | A monthly review queue for content editors on *existing* clients: which near-top-3 pages to look at first |
| Intended users | SEO and content leads, with a human check on every row |
| Out of scope | Automatic publishing or pruning; traffic forecasts; brand-new clients (use the rule or logistic regression); causal claims about edits |
| Training data | 451,660 labeled page-months, Feb 2025 to May 2026 |
| Evaluation | Rolling monthly split (Jan-Apr 2026), client holdout, sealed month (May→Jun 2026) |
| Headline metrics | Dev: AP 0.137, P@10 0.275 (base 2.2%). Sealed: AP 0.122, P@50 0.18 (base 1.6%) |
| Known failure modes | Panel-wide ranking shifts; unseen clients; low-volume pages near position 3 |
| Retrain / pause | Monthly retrain; fall back to the rule after two months below it |

Table: Table 4. Model card for the final ranking model.

## References

[@flyrank_release]: FlyRank. *FlyRank Internship Pseudonymized Warehouse Release v20260703.* Hugging Face dataset `FlyRank/internship-warehouse`, 2026.
[@duckdb]: Raasveldt, M., & Mühleisen, H. DuckDB: an Embeddable Analytical Database. *Proceedings of SIGMOD*, 2019.
[@sklearn]: Pedregosa, F., et al. Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830, 2011.
[@lightgbm]: Ke, G., et al. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *Advances in Neural Information Processing Systems 30*, 2017.
[@tashman2000]: Tashman, L. J. Out-of-sample tests of forecasting accuracy: an analysis and review. *International Journal of Forecasting*, 16(4), 437-450, 2000.
[@saito2015]: Saito, T., & Rehmsmeier, M. The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. *PLOS ONE*, 10(3), 2015.
[@kaufman2012]: Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data*, 6(4), 2012.
[@mitchell2019]: Mitchell, M., et al. Model Cards for Model Reporting. *Proceedings of the Conference on Fairness, Accountability, and Transparency (FAT\*)*, 2019.
[@flyrank_paper]: FlyRank. *The State of AI-Driven SEO in Numbers.* Data report, March 2026.
