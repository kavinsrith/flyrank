## @1
**The queue for July 2026**, built from June 2026 data: the ML-08 model (gradient-boosted trees), refit on every labeled month, scores all 70,270 June candidates.

How to read each row:
- `p_top3_next` is the model's estimated chance that the page averages a top-3 position next month.
- `reason_codes` says *why* in plain words (close to the top 3, already hit the top 3 on some days, improving, impressions rising).
- `action` is the suggested type of work.
- `confidence` comes from the probability (0.5+ is high, 0.3-0.5 medium) and drops a level if the page has low volume (under 300 impressions) or a volatile daily position.

Two design choices came from looking at the raw output:
- **A cap of 10 pages per client.** Uncapped, the top 50 came from just 3 clients, so one big site would eat the whole review budget. With the cap, the top 50 covers 11 clients.
- **Honest confidence.** Even the best-scored pages sit around a 40-70% estimated chance, and the backtest top-50 hit rate ranges from 2% to 60% depending on the month. So most of the top 50 is labeled low or medium, not high.

## @2
**Action mix:** 47 of the top 50 (and 188 of the top 200) are "protect + polish". These are pages already averaging position 3.0-3.7 that hit the top 3 on some days, where the right move is a light touch: tighten the title and intro, add internal links from strong pages, and avoid big rewrites. Three are "monitor". "Expand" only shows up once in the top 200, which tells me the model mostly rewards pages that are already nearly there, not pages that need new content.

**Who uses it:** a content or SEO lead, once a month, right after the month closes. They take the top 10-50 pages, check each one by hand, and decide which get work and which just get watched.

**What it's for:** deciding *where to look first*. It isn't a list of pages that will definitely rank, and it isn't proof that editing a page will move it.

**Where it stops being valid:**
- **When the whole panel shifts.** In April-May 2026 almost no page anywhere broke into the top 3 (base rate 0.14%), and every method, model or rule, scored about zero. When the panel-wide top-3 share drops sharply, read the queue as "least bad", not as likely winners.
- **On clients it hasn't seen.** On held-out clients the rule did about as well as the models (ML-09). A brand-new client with no history should get the rule, or logistic regression, not this queue.
- **On low-volume pages.** Under about 300 impressions a month, a page's average position can jump by luck. 28 of the top 50 are flagged for this or for volatility.
- **On anything causal.** Many top picks were already rising. The queue can't say whether an edit helped or the page would have moved anyway.

## @3
**Before acting on any page, a person checks:**
1. The live search results for the page's main query. Is the top 3 full of big brands, a featured snippet, or an AI overview that a page can't realistically beat?
2. Whether the page is the right page for that query, or whether another page on the same site is competing for it (cannibalization).
3. Whether the page already changed recently. If so, wait a month before touching it again.
4. Whether the row is one of the 28 in the top 50 flagged below (low volume or volatile position). Those need the most skepticism.

**No-go list (never automate these):**
- Auto-publishing rewrites, title changes or redirects based on the score.
- Deleting, merging or no-indexing pages because they *didn't* make the queue.
- Treating the probability as a forecast of traffic or revenue.
- Running "protect" pages through big rewrites. They're already close and a heavy edit can knock them back.
- Showing the queue to clients as "pages that will rank #1".

## @4
**What the backtest says to expect:** the model's monthly precision@50 beat the rule in 6 of the 8 months from Oct 2025 to May 2026, tied in April (both 0.02, when almost nothing broke through) and lost in May (0.18 vs 0.40). The swings follow the panel-wide top-3 share (last column), more than anything about the model.

**Retrain or pause triggers:**
- **Precision drop:** precision@50 for a newly-labeled month falls below the rule for 2 months in a row. Retrain, and switch the live queue to the rule (or logistic regression) until it recovers.
- **Regime shift:** the panel-wide share of pages averaging top 3 moves by more than about a third from one month to the next (like Feb to Mar 2026, 9.8% to 6.8%, or Mar to Apr, 6.8% to 2.9%). Flag the next queue as low confidence.
- **Base-rate collapse:** fewer than 0.5% of candidates broke through last month (like April 2026). Precision@K is meaningless that month. Don't judge the model on it, and don't retrain on it alone.
- **Input drift:** the share of candidates with GA4 data, or the number of active clients, changes by more than 20%.
- **Routine retrain:** every month, on all labeled months.

## @5
Exports for the paper: the top 200 of the capped queue goes to `work/outputs/action_queue.csv` (gitignored, since it's data), the action mix, confidence mix and monitoring table go to `work/outputs/playbook_summary.json` (committed as a receipt), and the monitoring chart goes to `work/figures/monthly_precision.png`.
