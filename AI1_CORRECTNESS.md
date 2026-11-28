# AI 1 correctness ledger

## Golden and acceptance rule

Use the V2.0 CPU reference/golden and exact integer intermediates. Acceptance is element-wise equality for raw BT, Block cost, SGM directional state/S, argmin, uniqueness/subpixel, LR, Q4, and depth. OpenCV is a separate comparator, not ground truth.

## Completed on current AI1 baseline

- Release build of `v1.5/source`; `custom_reference_equivalence` passed.
- Intel UHD `opencl_correctness`: 20 synthetic raw BT/Block/feature cases and all 35 hover pairs in both directions passed, 0 mismatch.
- Intel UHD `sgm_correctness` in streaming mode, tile 128: 32 synthetic cases including D=256 and hover35 both sides; 37,599,100,299 exact intermediate/Q4 comparisons, 0 mismatch.
- Intel UHD crafted WTA: 18,180 pixels exact.
- Historical RTX baseline validation: see `v1.5/CORRECTNESS.md` and `v1.6-1.7/CORRECTNESS.md`.

## Current BT/Block vector candidate

Synthetic verification passed on Intel UHD and RTX 4060. Intel hover35 raw cost checks passed both directions; full streaming SGM with `AI1_BT_VEC4=1 AI1_BLOCK_VEC4=1` passed 37,599,100,299 exact intermediate/Q4 comparisons with zero mismatch. See `AI1/results/intel-bt4-block4-sgm-correctness.log`.

WTA top-four candidate passed Intel UHD and RTX crafted tests (18,180 pixels per device), plus 32 RTX synthetic streaming cases. Combined BT4+Block4+WTA4 passed full hover35 SGM on both Intel UHD and RTX 4060: 37,603,084,776 exact intermediate/Q4 comparisons per device, zero mismatch. Streaming mode also passed on both with 37,599,100,299 exact comparisons. See `AI1/results/*wta*correctness.log` and `AI1/results/*full-sgm-correctness.log`.
