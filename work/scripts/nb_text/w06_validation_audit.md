## @1
Two findings from *The State of AI-Driven SEO* (FlyRank, March 2026). The paper is upfront that its ML pages are exploratory, which I appreciate. These questions are about how far each claim can be pushed.

**Finding #4, "The Freshness Multiplier":** the paper reports that 365+ day-old content refreshed within the last 30 days shows a 3.2x higher health score (10.7 to 34.5) and 57x more impressions (71 to 4,039) than old content that wasn't refreshed, and its recommendation says refreshing "produces" that lift.
- *Where the label comes from:* the outcome is the health score (built partly from impressions and position) and impressions in the same snapshot window that defines "refreshed within 30 days". It's a comparison between two groups at one point in time, not a before/after measurement of the same pages.
- *Does the design carry the claim?* Not the causal part. Teams usually refresh pages that are already getting attention or traffic, so high impressions could be the *reason* a page got refreshed rather than the result. There's also no comparison group of similar, untouched pages and no time ordering.
- *My question / suggestion:* compare the same pages' impressions in the 60 days before vs after each refresh, against matched pages of similar age and visibility that weren't refreshed, grouped by client (a difference-in-differences setup). If the lift survives that, "refresh produces lift" is a much stronger claim.

**ML appendix, "What Predicts Growth?":** a logistic regression separates growing from declining pages with 71% holdout accuracy on an 80/20 split.
- *Where the label comes from:* growth vs decline is the 30-day vs previous-30-day impressions trend. Some predictors ("days visible", recent impressions) are measured over that same window, so part of the answer may already be inside the features.
- *Does the validation carry the claim?* An 80/20 random split puts pages from the same client in both train and test, which flatters the score. Accuracy also needs its base rate: the paper's own table has about 74.8k growing vs 45.6k declining pages, so always guessing "growing" already scores about 62%. 71% is about 9 points of lift.
- *My question / suggestion:* report AUC or precision@K next to the base rate, use features from a window that ends *before* the trend window, and split by client and by time. Section 2 below shows how much that choice matters on my own model.

## @2
**Before (the naive split many notebooks use):** a random 80/20 split over all page-months, so months and clients are mixed between train and test.
**After:** the rolling time split from ML-08, plus a time + client-holdout version.

| split | model | P@50 | avg precision | AUC |
|---|---|---|---|---|
| random 80/20 (naive) | gradient-boosted trees | 0.33 | **0.365** | **0.940** |
| rolling time split | gradient-boosted trees | 0.25 | 0.137 | 0.877 |
| time + client holdout | gradient-boosted trees | 0.175 | 0.094 | 0.863 |

The random split makes the trees look **2.7x better** on average precision than the honest split. When the model has already seen other pages from the same client *and the same month*, it's partly grading itself on a world it has already seen. This is the same trap I flagged in the paper's 80/20 split above.

**The sealed month.** May 2026 features with June 2026 outcomes were never used for tuning or model choice. Opened once, here:

| method | P@10 | P@50 | avg precision | AUC |
|---|---|---|---|---|
| rule | **0.4** | **0.40** | 0.107 | 0.785 |
| logistic regression | 0.3 | 0.36 | **0.139** | 0.859 |
| gradient-boosted trees (pre-chosen) | 0.1 | 0.18 | 0.122 | **0.868** |

(70,894 candidates, base rate 1.6%. On the client-holdout version of this month, logistic regression comes out best: P@50 0.48 and AP 0.162, vs the rule's 0.40 and 0.132.)

**How I read this:** at the very top of the list, the simple rule wins on the sealed month. 20 of its top 50 broke into the top 3, vs 18 for logistic regression and 9 for the trees. June was a recovery month after May's panel-wide collapse, and pages sitting right at position 3 bounced back, which is exactly what the rule favours. Across the *whole* ranking, both models are better (higher average precision and AUC), so they order the long tail of candidates better than the rule does.

Across both checks the honest conclusion is: **the models add real ranking signal overall, but they don't reliably beat a sharp rule in the top 10-50, and on clients they've never seen the rule is about as good** (development client-holdout AP: rule 0.112, trees 0.094, logistic regression 0.091). The trees were chosen in ML-08 by a rule I fixed in advance, and I'm not switching after seeing the sealed month, because that would turn the test month into a tuning month. But the sealed result points to logistic regression as the more robust choice, and that's what I'd re-test first on the next untouched month.

The full metric set is printed as JSON below and saved to `work/outputs/validation_metrics.json`. That's the receipt for every number in the paper.

## @3
Four checks on the final feature set (test month March 2026, base rate 1.2%):

1. **No forbidden columns:** none of the label-derived or future columns (`pos_next`, `imps_next`, the label, IDs, the scoring-month flag) are in the feature matrix.
2. **Shuffled labels:** trained on shuffled labels, average precision collapses from 0.075 to 0.010, about the base rate. The real score comes from real signal, not from something in the pipeline.
3. **Planted leak:** adding next month's position as a feature jumps average precision to 0.991. That's what a leak looks like, and the final model is nowhere near it.
4. **Export-day snapshot fields:** dropping every `dim_content` field (search volume, competition, CPC, word count, keyword length, content type, intent) only moves average precision from 0.075 to 0.072. The model doesn't depend on metadata that might postdate month M.

## @4
**My boldest sentence (from my first draft):**
> "The model predicts which pages will break into Google's top 3 next month and beats the rule-based approach."

**Rewritten in safe language:**
> "On four development months, a gradient-boosted ranking of candidate pages placed more next-month top-3 pages in its top 10 than a transparent rule did on average (precision@10 0.275 vs 0.175, base rate 2.2%). On a sealed final month it ranked the full list better (average precision 0.122 vs 0.107), but the rule found more breakthroughs in its top 50. The advantage mostly disappears on clients the model never saw, and it says nothing about *why* pages move or whether editing them causes a move. The output is a decision-support list for human review."

Why: "predicts" turns into "ranked, measured on these months", the comparison gets its numbers and base rate, the sealed-month and new-client caveats come along, and the causal and "Google algorithm" readings are ruled out explicitly.
