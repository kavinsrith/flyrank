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
| logistic regression | **0.275** | **0.270** | 0.124 | 0.873 |
| gradient-boosted trees | **0.275** | 0.250 | **0.137** | **0.877** |

Both models beat the rule on every metric. Their precision@10 is about 1.6x the rule's, and they tie each other there. Logistic regression is slightly better at precision@50, and the trees are best on average precision and AUC, so they order the whole list best. Month by month: January is easy for everyone (P@10 of 0.5-0.6). In February the models hit 0.5 and 0.3 vs the rule's 0.1. In March the trees hit 0.3 while logistic regression gets 0.1 and the rule 0. In April *everything* is about 0, because only 103 of 72,734 candidates broke through that month (the panel-wide shift from ML-04).

**With clients held out, the edge disappears:** the rule's average precision (0.112) is actually higher than the trees' (0.094) and logistic regression's (0.091), with precision@50 about the same (0.18 vs 0.175 vs 0.155). Part of what the models learn is client-specific, so on a site they've never seen, a sharp rule is just as good.

**Decision:** by the pre-set rule (highest development-month average precision), **gradient-boosted trees** become the final model for the monthly queue of existing clients, which is the time-split setting. For a brand-new client, the rule or logistic regression is the safer choice.

## @4
**What the trees lean on** (permutation importance, March 2026): average position dominates (0.033 drop in AP when shuffled). Next come **coverage** (the share of days in the month with impressions and a valid position, 0.018), **share of days already in the top 3** (0.014), **impressions** (0.010) and **two-month momentum** `pos_delta_2` (0.008). Best-day position and content age add a little, and client context much less than I expected.

So beyond "how close is it", the model rewards pages that show up *consistently*, already spend part of the month in the top 3, and have real volume. That's information the rule ignores.

**Where it's wrong:** the top-50 hits and misses sit at the same average position (3.11 vs 3.12). The hits spent slightly more days in the top 3 (0.56 vs 0.52), had more volume (median 1,852 vs 1,407 impressions) and fell less the month before (-0.20 vs -0.59 positions), but those differences are small. Like the rule, the model's top picks are mostly pages right on the top-3 line, and whether they tip over looks partly like noise. The top-50 hit rate by month (0.54, 0.18, 0.26, 0.02) follows the panel-wide base rate. **When the whole panel shifts, no ranking saves you.** That's the main limit I carry into ML-09 and the playbook.
