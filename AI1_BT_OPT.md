# AI 1 BT optimization

## Baseline

`v1.5/source/cost.cl::bt` maps each global id to one valid pixel and a chunk of disparities. Output is pixel-major with contiguous disparity. In production, target feature data is reversed in memory, so increasing disparities read contiguous target bytes. Source feature values are invariant across the disparity chunk and are reloaded in the loop; source and target feature layout is public to the matching kernels and will remain unchanged.

## Candidate

`bt_vec4` computes four adjacent disparities with OpenCL C 1.2 `uchar4` loads/stores and `short4` exact arithmetic. Host dispatch is opt-in with `AI1_BT_VEC4=1`, only when D is divisible by four. The existing `bt` remains the default and fallback, including non-multiple-of-four D. No public cost-volume layout or output type changes.

## Correctness / performance

- The candidate is wired into both the standalone cost backend and the production `OpenClSgm` execution path (including feature resident full-volume mode). It remains opt-in and the reverse direction retains the scalar arithmetic inside the vector work item.
- Intel UHD synthetic and hover35 raw BT/Block tests passed. Full streaming SGM with BT4 and Block4 enabled passed hover35 in both directions: 37,599,100,299 exact intermediate/Q4 comparisons, 0 mismatch.
- The combined BT4+Block4+WTA4 configuration also passed full RTX 4060 hover35 streaming equivalence with 37,599,100,299 exact comparisons and no mismatch.
- RTX 4060 long A/B (50 warmups + 525 frames): BT Event median improved 1.511→1.297 ms. End-to-end median/p95 changed 48.700/50.075→48.526/50.096 ms, so the Kernel gain does not produce a measurable full-pipeline win. Intel performance remains unmeasured cleanly.
- Rejected alternative: no Local Memory cache is introduced before measurement; D accesses shift across neighboring target pixels, while repeated source bytes may already be cached. Local Memory would add cooperative loading and barriers and could reduce occupancy.
