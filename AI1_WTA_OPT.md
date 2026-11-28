# AI 1 WTA optimization

## Baseline analysis

`wta16/32` preserves first-index argmin ties. Layout 0 reads each score once for argmin and again for the uniqueness competitor; layout 1 performs two reductions and uses local memory. Competitor excludes `best-1..best+1`; uniqueness uses integer multiplication; Q4 subpixel interpolation uses signed division truncating toward zero.

## Candidate

`wta_top4_16/32` and streaming `wta_tile_top4_16/32` retain four lowest `(cost,index)` pairs during one score scan. The legal uniqueness competitor is the first retained entry outside `best±1`: at most three indices are excluded, so if an eligible competitor exists, it must be in the top four. Sorting pairs by cost and then index preserves the original first-index argmin tie rule. D=2/3 edge cases naturally have fewer than four valid entries and preserve the no-competitor sentinel. The integer uniqueness test and signed Q4 interpolation are unchanged. Enable experimentally with `AI1_WTA_TOP4=1`; default kernels remain unchanged.

The opt-in candidate is wired to full and streaming `OpenClSgm` and the crafted WTA diagnostic path. Intel UHD and RTX crafted tests (18,180 pixels each), 32 RTX streaming synthetic cases, and hover35 full SGM on both devices passed exactly with BT4/Block4 enabled. RTX long A/B (50 warmups + 525 frames) showed WTA Event median 4.550→5.892 ms and end-to-end median/p95 48.700/50.075→50.363/52.375 ms; reject this candidate for now due to the measured regression.

## Existing validation

The crafted WTA test covers 18,180 pixels across D=2/7/16/128/256, minD 0/-128/+3, uniqueness 0/10/100, int16/int32, ties, positive/negative subpixel cases, and rejection cases. Historic RTX WTA layout AB favors layout 0. Candidate remains unaccepted until same-input local GPU correctness and A/B timing complete.
