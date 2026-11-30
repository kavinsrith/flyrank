# Which pages break into Google's top 3 next month? A leakage-checked ranking study

<p class="byline">Kavin Sritharan · FlyRank ML Internship (Applied Search Intelligence track) · Repo: <a href="https://github.com/kavinsrith/flyrank-ml-track">github.com/kavinsrith/flyrank-ml-track</a></p>

## Abstract

<div class="abstract" markdown="1">
Content teams have far more pages sitting just outside Google's top 3 than they can work on, so the useful question is which of them to look at first. Using the FlyRank pseudonymized warehouse (78.8M daily search rows, 57 clients with candidate pages, Feb 2025 to Jun 2026), I built 521,930 page-month snapshots of pages ranking between positions 3 and 20, and labeled each by whether it averaged a top-3 position the *following* month (base rate 2.75%). A transparent "closest to the top 3, plus momentum" rule was compared against logistic regression and gradient-boosted trees under a rolling month-by-month split, a client holdout and one sealed month. On four development months the trees improved average precision over the rule (0.137 vs 0.101) and precision@10 (0.275 vs 0.175). On the sealed month the models ranked the full list better but the rule found more breakthroughs in its top 50, and on unseen clients the rule was about as good. The output is a monthly, reason-coded review queue for human editors, not a forecast of rankings and not evidence that edits cause movement.
</div>

## 1. Problem framing

Every month a content team faces thousands of pages that rank on page one but just outside the top 3, where most clicks go. They can realistically review a few dozen. **The decision this work supports is which pages to look at first.**

- **Unit of analysis:** one page in one month (page-month).
- **Output:** a probability-ranked review queue, with a reason code, a suggested action and a confidence label for each page.
- **Action:** an editor checks the live search results and the page, then decides whether to lightly polish it (title, intro, internal links), expand it, or just monitor it.
- **Cost of a wrong call:** a false positive wastes editor time, and a heavy edit can even knock a near-top page back. A false negative misses a cheap chance. Capacity is the bottleneck, so the top of the list matters most, which makes precision@K the main metric, with average precision as the whole-list check.
- **Why ML at all:** being close to the top 3 matters most, but *how* a page got there changes the odds a lot. At positions 4-5, pages that already hit the top 3 on some days broke through 5.6% of the time vs 1.3% for pages that never did. Clients also differ (0-6.3%). A model can weigh these together. A single if-statement can't.

## 2. Data safety

- **Source:** the FlyRank pseudonymized warehouse release (v20260703), read as Parquet with DuckDB. I used `fact_content_daily_performance` (78,835,655 daily rows, 2025-01-27 to 2026-06-30), `dim_clients` and `dim_content`.
- **What I built:** 1,487,681 page-months, then **521,930 candidate page-months** (average position 3-20, at least 100 impressions) from 57 clients. Of these, 451,660 have a known next-month outcome and 70,270 (June 2026) are the live scoring month.
- **Two data issues found and fixed:**
    1. **Impossible positions.** Of 28.97M days with impressions, 1,393,857 (4.8%) had position 0 and 652,690 (2.3%) had a position between 0 and 1. My first panel averaged these in, which created fake breakthroughs. Excluding them moved the base rate from 3.4% to 2.75%.
    2. **Non-deterministic row order.** DuckDB doesn't guarantee row order, so client draws and score ties changed between runs. The panel is now sorted, and reruns are identical.
- **Leakage controls:** features only use month M or earlier, and the label only uses M+1 (verified: 0 misaligned rows). Same-window trend buckets, the query table (whose window overlaps the labels) and export-day update dates are excluded. IDs are used only for joins and splits.
- **Public safety:** only pseudonymized IDs and aggregates appear anywhere. No client names, URLs, queries or titles.

<img src="img/panel_top3_share.png" alt="Share of pages in the top 3 by month">
<span class="caption">Figure 1. Across the whole panel, the share of pages (50+ impressions) averaging a top-3 position fell from about 9-10% to 0.6% in May 2026. Every result below has to be read against this shift.</span>

## 3. Baseline

A transparent rule an experienced SEO person would use:

`score = -(position - 3) + 1[improved 1+ spots vs last month] + 1[hit the top 3 on any day this month]`

It outputs reason codes (`close_to_top3`, `touched_top3_this_month`, `position_improving`, `impressions_rising`). On the four development months (Jan-Apr 2026) it reached **precision@10 = 0.175 and precision@50 = 0.16** against a 2.2% base rate, about 7x random at P@50. Its top picks are pages sitting right on position 3.0-3.1. On the newest checkable month, 10 of its top 20 broke through (base rate 1.6%).

## 4. Model

- **Methods:** logistic regression (median-imputed with missing flags, standardized, balanced class weights, C = 0.5) and gradient-boosted trees (`HistGradientBoostingClassifier`, 300 trees, learning rate 0.05, 31 leaves, at least 200 rows per leaf).
- **Features (24):** monthly position, best-day position, daily volatility, share of days in the top 3, coverage (share of days with a valid position), one- and two-month position change, impressions and their growth, CTR, content age, GA4 engaged rate (where available), keyword demand, competition, CPC, word count, keyword length, content type and intent, and client-month context (the client's share of pages in the top 3, and its median position).
- **Target:** `label_top3_next` = 1 if the page averages position 3 or better next month, with at least 50 impressions.
- **Discipline:** hyperparameters were fixed on Oct-Dec 2025, *before* looking at the development months. The selection rule, best mean average precision on the development months, was also set in advance. It picked the trees.

## 5. Evaluation

**Split design:** rolling-origin by month. For each test month, the model trains only on earlier months, whose outcomes are known by then. There's a client-holdout variant (about 30% of clients removed from training and scored separately) and one **sealed month** (May 2026 features, June outcomes), opened once after the model was chosen.

| setting | method | P@10 | P@50 | avg precision | AUC |
|---|---|---|---|---|---|
| dev months, time split (base 2.2%) | rule | 0.175 | 0.160 | 0.101 | 0.853 |
| | logistic regression | 0.275 | 0.270 | 0.124 | 0.873 |
| | gradient-boosted trees | 0.275 | 0.250 | 0.137 | 0.877 |
| dev months, unseen clients | rule | 0.275 | 0.180 | 0.112 | 0.862 |
| | logistic regression | 0.275 | 0.155 | 0.091 | 0.863 |
| | gradient-boosted trees | 0.175 | 0.175 | 0.094 | 0.863 |
| sealed month (base 1.6%) | rule | 0.4 | 0.40 | 0.107 | 0.785 |
| | logistic regression | 0.3 | 0.36 | 0.139 | 0.859 |
| | gradient-boosted trees | 0.1 | 0.18 | 0.122 | 0.868 |

<img src="img/p50_by_month.png" alt="Precision at 50 by development month">
<span class="caption">Figure 2. Precision@50 by development month. Everything collapses in April 2026, when only 103 of 72,734 candidates broke through.</span>

**How much the split matters:** with a random 80/20 split over all page-months, the trees score AP 0.365 and AUC 0.940. That's **2.7x** the honest time-split AP. Mixing months and clients in train and test lets the model grade itself on a world it has already seen.

**Leakage audit (passed):** no forbidden columns. Shuffled labels collapse AP to the base rate (0.010 vs 0.075). A planted leak (next month's position) jumps AP to 0.991, which shows the audit would catch one. Dropping every export-day metadata field barely moves AP (0.072). Receipts: `work/outputs/validation_metrics.json`.

**Error analysis:** the models' top-50 hits and misses sit at the same average position (3.11 vs 3.12). Hits spent slightly more days in the top 3 and had more volume, but the differences are small. Near the top, whether a page tips over line 3 is partly noise.

## 6. Interpretation

- **The models do find signal the rule ignores.** Permutation importance puts average position first, then **coverage** (showing up consistently), **share of days already in the top 3**, **volume** and **two-month momentum**. Pages that are present every day, already spend part of the month in the top 3 and have real impressions are the likeliest to tip over.
- **But that signal mostly helps the middle and long tail of the list.** In the top 10-50, a sharp rule is hard to beat, and on the sealed month it won outright. This is a real, negative-leaning result and I'm reporting it as is.
- **It doesn't transfer to new clients.** Some of what the models learn is client-specific.
- **The biggest driver of month-to-month performance isn't the model, it's the panel.** When the share of top-3 pages collapses, no ranking finds breakthroughs that don't happen.
- **The trees aren't clearly the most robust choice.** They were chosen by the pre-set rule, but logistic regression did better on the sealed month. I didn't switch after seeing the test, since that would make it a tuning month. Logistic regression is the first thing I'd re-test on the next untouched month.

## 7. Recommendation

For **July 2026**, the playbook scores all 70,270 June candidates with the final model, caps the list at 10 pages per client (uncapped, the top 50 came from just 3 clients, while capped it covers 11) and labels confidence honestly: of the top 50, 4 are high, 17 medium and 29 low. 47 of the top 50 are **"protect + polish"** pages already averaging position 3.0-3.7: tighten the title and intro, add internal links from strong pages, no big rewrites.

<img src="img/reason_codes_top50.png" alt="Reason codes in the top 50">
<span class="caption">Figure 3. Reason codes behind the top 50 of the live queue.</span>

**How an editor would use it tomorrow:** take the top 10-20, check each page's live search results (is the top 3 winnable?) and check for a competing page on the same site, skip anything edited in the last month, and be most skeptical of the 28 rows flagged for low volume or a volatile position.

**Never automate:** publishing rewrites or redirects from the score, pruning pages because they *missed* the queue, or treating the probability as a traffic forecast.

**Monitoring:** retrain monthly. Fall back to the rule if precision@50 trails it for two straight months, and flag the queue as low confidence when the panel-wide top-3 share moves by more than about a third in a month.

<img src="img/monthly_precision.png" alt="Monthly precision@50, model vs rule vs base rate">
<span class="caption">Figure 4. Monthly precision@50 for the model and the rule against the base rate (Oct 2025 to May 2026). The model led in 6 of 8 months, tied in April and lost in May.</span>

**Confidence and limits:** this is decision support. It can't show that editing a page causes it to rise, it says nothing about how Google's algorithm works, and its edge shrinks on unseen clients and during panel-wide shifts.

## 8. Reproducibility

Everything reruns from a fresh clone of the repo:

1. Request access to `FlyRank/internship-warehouse` on Hugging Face and add a **read** token to Colab Secrets as `HF_TOKEN`.
2. Open any notebook in `work/notebooks/` with its Colab badge and run all. The setup cell clones the repo, downloads the release once (about 1.2 GB) and builds the panel with `work/scripts/panel.py`.
3. Order: `w02` (framing), `w03` (data contract), `w04` (baseline), `w05` (models), `w06` (validation and sealed month), `w07` (playbook), `capstone`.

Seeds are fixed (`random_state=42`), rows are sorted deterministically, and the sealed-month frame is built in `w06_validation_audit.ipynb`, section 2. Its metrics are committed in `work/outputs/validation_metrics.json`, and the playbook summary in `work/outputs/playbook_summary.json`. Environment: Colab's default Python 3 with `duckdb`, `huggingface_hub`, `scikit-learn`, `pandas` and `matplotlib`. This page is generated from `work/capstone_report.md` by `work/scripts/build_paper.py`.

## 9. Acknowledgments & data credit

Built on the FlyRank ML Internship dataset (pseudonymized warehouse release v20260703), provided by [FlyRank](https://flyrank.ai). All identifiers are pseudonymized; no client-identifying information appears in this work. Thanks to the FlyRank team for the starter pipeline, the data dictionary and the research paper that ML-09 critiques.
