## @1
*Optional stretch notebook (the ML-06 card was retired on 2026-07-13). It runs on the starter CSV so it reproduces in seconds. My warehouse-scale signal work is in ML-03, ML-07 and ML-08.*

Every key field is heavy-tailed. Impressions and word count span several orders of magnitude, and CTR is mostly near zero with a long tail, so I compare medians and ranks instead of means.

## @2
Three common beliefs, tested on the starter data:
1. **Better position means higher CTR: CONFIRMED.** Spearman between position and CTR is -0.36 on pages with real position data and 100+ impressions.
2. **Longer content grows: MIXED.** Growing pages have a median of 2,848 words vs 2,909 for declining ones (-2%), so length isn't the lever.
3. **Stale pages decline more: OPPOSITE.** Pages not updated in 180+ days declined *less* often (47.1%) than fresher pages (54.2%). Stale pages here are a small group (99% of pages were updated within about 106 days), and the ones that survive untouched may be stable evergreen pages.

## @3
FlyRank's `stale_visible_page` reason code assumes a page that hasn't been updated in 180+ days but still gets 500+ impressions is a decline risk. On the starter data the flag fires on only **17** visible pages, and 94% of them declined vs 59.5% of other visible pages, with the same direction in 75% of the clients that have both groups. So the assumption holds *directionally*, but 17 pages is far too few to trust the size of the gap, and it sits next to section 2's finding that staleness in general does *not* go with decline. My verdict is MIXED: the flag points at a real but rare pattern.

## @4
For a content team: position is the strong, consistent signal, while length and staleness are weak, inconsistent ones. Use staleness as a reason to *look* at a page, not as proof it's declining. This lines up with my warehouse result that position, coverage and days already in the top 3 matter most.
