# AI 1 integration notes

- Common base: `715c4d088d74fdf4f517bbaec4b44599c0e2bacb`.
- AI1 branch only: `experiment/rk3576-v2.1-cost-wta`.
- Do not modify AI2, V2.0 original, or product default backend.
- BT, Block, and WTA top-four candidates are opt-in environment-controlled experiments; baseline kernels remain default.
- `cost_`/`sum_` public layouts remain unchanged. OpenCL remains `-cl-std=CL1.2`.
- Do not integrate any candidate until synthetic and hover35 exactness, CPU reference equivalence, uncontended Intel and RTX performance, full pipeline p50/p95, CPU time, memory, launch count, and kernel resource records are attached.
- Current status: combined BT4/Block4/WTA4 passed standard full hover35 exactness on Intel and RTX (37,603,084,776 comparisons per device), and streaming exactness on both (37,599,100,299). RTX 50+525 A/B shows Block4 is promising, BT4 has no end-to-end gain, and WTA4 regresses. Intel performance A/B was contaminated by concurrent AI2 benchmarking, so none is selected for cross-device integration. No board/SSH work is part of this phase.
- Left/right BT/Block volume reuse is not implemented: although the pointwise BT metric is symmetric for a matched image pair, valid x intervals, disparity sign, clamp behavior, and block-window coordinates differ between directions. Reuse requires an explicit coordinate/border mapping proof and element-wise comparison before it is safe.
