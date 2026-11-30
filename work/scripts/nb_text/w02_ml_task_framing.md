## @1
**Ranking, built on a binary classifier.** Every month, each candidate page (average position 3-20, at least 100 impressions) gets a probability of averaging a top-3 position *next* month, and the queue is those pages sorted by that probability. I care about the order more than the exact probability, since a reviewer works the list top-down until they run out of time.

Clustering doesn't fit because there's a clear outcome to predict. Plain regression on next month's position would spend effort being accurate about pages at position 18 that nobody is going to act on. The table below shows why ranking matters at all: candidates went from about 10k pages a month in mid-2025 to about 71k by spring 2026, and only a few percent of them break through.

## @2
**Target: `label_top3_next` = 1 if the page's impression-weighted average position in month M+1 is 3 or better, with at least 50 impressions that month.**

It's an *observed outcome* from Search Console in the following month, not a rule someone wrote and not a product flag. It's also not built from `trend_direction` / `trend_pct`, which are same-window buckets. The 50-impression floor stops a page with 4 impressions at position 2 from counting as a breakthrough.

The check below recomputes the label from the month M+1 columns and it matches. Pages with no data at all next month (0.9% of labeled rows) count as 0, since they clearly didn't reach the top 3.

## @3
**Metric: precision@10 inside each month**, because a reviewer realistically looks at around 10 pages a month. Precision@50 and average precision are the backups, since @10 is noisy (one page = 10 points).

"Good" means two things: clearly above that month's base rate (what a random top 10 would score) *and* above the transparent rule baseline from ML-07. Accuracy is useless here. The base rate swings from 0.2% to 11% by month, so "always predict no" would be 89-99.8% accurate and completely useless.

The table already shows the rule is strong in some months (P@10 = 0.5-0.6) and gets nothing right in others (Feb-Apr 2026). That's the bar a model has to clear.

## @4
**One row = one page in one month (page-month).** There are 507,820 candidate page-months: 437,689 with a known outcome, plus 70,131 from June 2026, the newest month, whose outcome (July) isn't in the data yet. They cover 131,573 pages from 57 clients. The grain check below confirms there are no duplicate (page, month) rows.

## @5
**Because the signals interact, and the right thresholds move over time.**

- Being close to the top 3 matters most, but *how* a page got there changes the odds a lot. At positions 4-5, pages that already hit the top 3 on some days of month M broke through **7.0%** of the time, vs **1.4%** for pages that never did (5x). At positions 7-10 it's 2.0% vs 0.2% (10x).
- Momentum adds less than you'd think on top of position. At positions 3-4 it's 19.5% if the page improved by 1+ spots vs 16.4% if not.
- Clients differ a lot. Among clients with enough data, the breakthrough rate ranges from 0% to 7.2% (median 1.0%), so the same page profile means different things on different sites.

An if-statement can capture one of these at a time. Weighing position, best day, volatility, momentum, demand and client context together is what a model is for. And since the panel-wide share of top-3 pages dropped sharply in spring 2026 (see ML-04), any hand-tuned thresholds would go stale anyway.
