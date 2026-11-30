## @1
*Optional stretch notebook (the ML-05 card was retired on 2026-07-13, and its core lives in ML-04). It repeats the leakage hunt on the starter CSV so it runs in seconds. The warehouse version of every check is in ML-04 and ML-09.*

The vector below uses log-scaled volumes, CTR, position with `0 = no data` turned into missing plus a `has_position` flag, word count with a `has_word_count` flag (missingness follows content type, so a blind fill would leak the category), age, freshness, engagement, and one-hot content type and intent.

## @2
Missing values are left as missing (gradient-boosted trees handle them) and paired with `has_` flags. Every feature exists before the prediction point: they're 90-day aggregates or page metadata. None come from the label window.

## @3
The hunt: I added the two most tempting columns one at a time and measured average precision on held-out clients.
- `trend_pct` is the exact number the `declining` label is computed from.
- last-30 vs previous-30 impressions defines the same window as the label.

The clean vector scores AP 0.613 against a 0.559 base rate. Adding either column jumps it to **1.000**, a perfect score. That's not a better model, it's reading the answer. It's the same check that passed on my warehouse features in ML-09, where a planted leak jumped to 0.99 and the real features stayed honest.

## @4
These fields are refused, with the reason for each listed below.
