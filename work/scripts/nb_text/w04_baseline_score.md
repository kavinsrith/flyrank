## @1
**The rule, in plain words:** rank every candidate page by how close it already is to the top 3, and nudge it up for recent momentum.

`score = -(position - 3) + 1 if it improved by 1+ spots vs last month + 1 if it hit the top 3 on any day this month`

**Reason codes it can output** (a page can have several):
- `close_to_top3`: average position within 2 spots of the top 3
- `touched_top3_this_month`: ranked top 3 on at least one day in month M
- `position_improving`: up by 1+ spots vs the previous month
- `impressions_rising`: impressions up 25%+ vs the previous month
- `model_pattern`: none of the above (only shows up later, for model picks)

It's a fair baseline because it only uses month-M information, the same inputs the model gets, and it's what an experienced SEO person would do by hand.

## @2
Scored on the same four development months the model is compared on in ML-08 (Jan-Apr 2026):

- **Precision@10:** 0.6, 0.1, 0.0, 0.0 (mean 0.175)
- **Precision@50:** 0.40, 0.12, 0.10, 0.02 (mean 0.16), against an average base rate of 2.2%. So on average the rule's top 50 holds about 7x more breakthroughs than a random 50.

It falls apart from February on, which lines up with the panel-wide ranking shift in ML-04. When almost nothing reaches the top 3, "closest to the top 3" stops being enough.

The live queue ranks all 70,270 June 2026 candidates and is written to `work/outputs/baseline_action_score.csv`. That file is gitignored on purpose, since it's data, not code.

## @3
I reviewed the top 20 for **May 2026**, the newest month whose outcome (June) is known, so every pick can be checked: **10 of 20 broke into the top 3**, against a base rate of 1.62% for that month (about 30x random).

But look at who the 20 are: every one averages position 3.0-3.1, already hit the top 3 on some days, and gets the same four reason codes and the same action. The rule is basically picking pages sitting right on the line. That's why the confidence column says "medium" across the board. The rule has no way to tell these pages apart.

The "what would make it wrong" column flags the main risk for each pick: low volume (position jumps by luck), a volatile daily position, or another panel-wide shift like May 2026.

## @4
**The misses look almost identical to the hits on the rule's own inputs:** average position 3.04 vs 3.05, best day 1.29 vs 1.39, share of days in the top 3 0.56 vs 0.59. So the rule *can't* separate them. That's the opening for a model that also sees volume, volatility and client context.

Two things stood out. First, the hits had *lower* volume (median 447 vs 653 impressions) and *more* volatile positions (daily std 4.1 vs 2.7). Part of what counts as a "breakthrough" here is a low-volume page wobbling from 3.05 to 2.95. That's a real limit of a hard cutoff at position 3, and I come back to it in ML-09. Second, the 10 misses are spread over 6 clients, so it isn't one weird site.

**Leakage check:** the rule only reads `gap_to_top3`, `pos_delta_1`, `days_top3` and `imps_growth`, all from month M or earlier. The dataset ships no product flags, so there's nothing circular to leak in.
