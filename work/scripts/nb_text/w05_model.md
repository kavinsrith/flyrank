## @1
I compare two models from the toolkit against the ML-07 rule:

- **Logistic regression:** median-imputed with missing-value flags, standardized, `class_weight="balanced"`, `C=0.5`. It's a strong, readable linear baseline and it shows whether the signal is mostly additive.
- **Gradient-boosted trees** (`HistGradientBoostingClassifier`: 300 trees, learning rate 0.05, 31 leaves, at least 200 rows per leaf, L2 = 1). They handle missing values natively and can learn interactions like "position band x already touched the top 3", which ML-03 showed matter.

Hyperparameters were fixed on three *earlier* months (Oct-Dec 2025) before I looked at the development months. Shallower, more regularized trees did worse there, so I kept these defaults. **The selection rule was also fixed in advance: the model with the highest mean average precision on the development months becomes the final model.**

## @2
**Rolling-origin split by month.** For each test month M, the model trains only on labeled rows from months before M. Their labels come from months up to M, so they're known by the time the queue for M is built, and nothing from the future gets in. There are four development months (Jan-Apr 2026), shown below.

On top of that, a **client-holdout** version removes about 30% of clients from training in each fold and scores only them. That tests whether the model works on a site it has never seen.

May 2026 (outcome = June 2026) is sealed and only opened once, in ML-09.

## @3
**Mean over the 4 development months (time split), base rate 2.2%:**

| method | P@10 | P@50 | avg precision | AUC |
|---|---|---|---|---|
| rule (ML-07) | 0.175 | 0.160 | 0.101 | 0.853 |
| logistic regression | 0.275 | 0.270 | 0.124 | 0.873 |
| gradient-boosted trees | **0.350** | 0.265 | **0.134** | **0.877** |

Both models beat the rule. The trees double the rule's precision@10, and both models get about 1.7x its precision@50. Month by month: January is easy for everyone (P@10 of 0.5-0.6). In February both models hit 0.5 vs the rule's 0.1. In March the trees hit 0.4 while logistic regression gets 0.1 and the rule 0. In April *everything* is about 0, because only 103 of 72,734 candidates broke through that month (the panel-wide shift from ML-04).

**With clients held out, the edge mostly disappears:** logistic regression AP 0.065 vs rule 0.057 vs trees 0.053, and P@50 0.09 vs 0.05 vs 0.05. The held-out groups also happen to have a very low base rate (0.4%). The trees lean on patterns from clients they've already seen, so they don't transfer to new sites any better than the rule does.

**Decision:** by the pre-set rule, **gradient-boosted trees** become the final model for the monthly queue. That queue is for existing clients, which is exactly the time-split setting. For a brand-new client, logistic regression is the safer fallback.

## @4
**What the trees lean on** (permutation importance, March 2026): average position dominates (0.058 drop in AP when shuffled). Next come **coverage** (the share of days in the month with impressions and a valid position, 0.029), **impressions** (0.024), **two-month momentum** `pos_delta_2` (0.014) and **client context** (`client_top3_share`, 0.013). Best-day position and CTR matter much less once those are in.

So beyond "how close is it", the model rewards pages that show up *consistently* with real volume and have been climbing for two months. That's information the rule ignores.

**Where it's wrong:** the top-50 hits and misses look almost the same (median position 3.18 vs 3.14, best day 1.19 vs 1.12, share of days in the top 3 0.52 for both). Like the rule, the model's top picks are mostly pages sitting right on the top-3 line, and whether they tip over looks partly like noise. The top-50 hit rate by month (0.58, 0.22, 0.24, 0.02) follows the panel-wide base rate. **When the whole panel shifts, no ranking saves you.** That's the main limit I carry into ML-09 and the playbook.
