# AI 1 cost, Block, and WTA profile

## Scope and source of truth

The common base is `715c4d088d74fdf4f517bbaec4b44599c0e2bacb`. The active GPU implementation is `v1.5/source`: `v1.6-1.7/README.md` states that the final GPU build reuses V1.5 source. The adjacent `v1.6-1.7/source/opencl_cost.cpp` is a later CPU experiment copy and omits BT kernel argument 13 (`reverse`); do not use it as the GPU baseline. A probe build of that copy failed with `CL_INVALID_KERNEL_ARGS`; it is not a performance result.

OpenCL kernels compile with `-cl-std=CL1.2`. Dataset: `next-20261123/data-hover35`, 35 unique 816x608 pairs. Parameters: D=128, K=5, P1=200, P2=800, cap=63, uniqueness=10, three SGM paths, both stereo directions.

## Kernel mapping and access analysis

- `bt`: global id maps to `(valid pixel, disparity chunk)`; chunk size is `SGBM_CL_LAYOUT` (normally 4). `d` is the innermost output dimension, so writes are contiguous across work-items when chunk is 1 or 4. Source feature scalars repeat for each disparity chunk; target feature loads shift with disparity and are contiguous in the reversed target planes for the normal production call (`reverse=0`). The six target planes and four bounding planes are independent structure-of-arrays planes. The current per-d work repeats scalar loads and address/clamp arithmetic; the driver cache may satisfy repeated source reads, but no hardware counter here proves cache reuse.
- `box_h`: one work-item computes one `(row,x,d)` result and rereads K=5 raw costs. Adjacent disparity work-items are contiguous; horizontal neighbors are D bytes apart. The ushort horizontal buffer is global and then read by `box_v`.
- `box_v`: one work-item sums K=5 ushort values for one `(row,x,d)`, writes compact ushort or int32 Block cost. Vertical source accesses are separated by `N*D`; no local cache is used.
- `wta16/32`: layout 0 assigns one work-item per pixel and scans S twice (argmin then competitor excluding best±1), no local memory or work-group barriers. Layout 1 assigns a work-group per pixel and uses two local reductions; it reduces per-lane serial work but adds local storage and barriers. Tie, uniqueness, and signed integer subpixel rules are specified in `v1.6-1.7/OPENCL_WTA.md`.

## Candidate resource/traffic model (theory, not hardware counters)

- BT4 keeps the same uchar raw volume, so the theoretical volume write count is unchanged. It performs four disparities per work item; normal target-plane loads become contiguous `uchar4` accesses. Source feature values are still broadcast/repeated per vector instruction. Reverse mode uses scalar lane calculations because stored target addresses descend.
- Block4 keeps the same ushort horizontal volume and cost volume; it does not eliminate a global pass. For each output vector it reads `K` vectors from the raw volume and writes one `ushort4`, the same byte count as scalar work but fewer work items/address calculations.
- WTA top-four reads each score once in its scan plus up to two subpixel neighbors, compared with two full scans in scalar layout 0. It uses four private `(cost,index)` pairs per work item. The layout-1 reduction declares 1024-int arrays for costs and indices (8 KiB combined); runtime `CL_KERNEL_LOCAL_MEM_SIZE` must be recorded to see whether the compiler removes unused entries for a chosen WG.
- No candidate changes raw/horizontal/cost/sum buffer dimensions or public layout. Theoretical traffic reductions do not establish a hardware speedup.
- Runtime compiler reports for WTA top-four: RTX 4060 full kernels report 8,196 bytes local and 64 bytes private; Intel UHD reports 0 local and 64 private. Streaming tile kernels report no local allocation on either device (RTX 32 bytes private, Intel 0). These are `CL_KERNEL_*_MEM_SIZE` compiler reports, not measured physical register counts.
- For 816x608, D=128, K=5, minD=0 (N=689, BT rows=612), theoretical per-frame BT volume traffic with no cache reuse is 647,682,048 feature bytes read plus 53,973,504 raw bytes written. Horizontal Block reads 269,867,520 raw bytes and writes 107,947,008 ushort bytes; vertical Block reads 268,103,680 horizontal bytes and writes 107,241,472 narrow cost bytes. These are algorithmic byte counts, not measured DRAM transactions; caches and repeated border clamping change physical traffic.

## Existing, completed work (reuse; not rerun)

- RTX 4060 final V1.6–V1.7: T256/WG64: processing mean/median/P95 39.694/39.606/41.072 ms, CPU 43.130 ms/frame, 116.404 MiB buffers, 46 launches/frame. T608/WG64: 39.106/39.086/40.508 ms, CPU 42.578 ms/frame, 264.431 MiB, 18 launches. These are historic RTX results from `v1.6-1.7/RESULTS.md`, not fresh AI1 measurements.
- RTX 4060 WTA layout AB (WG64): layout0 51.883 ms processing median 51.828 ms and WTA event 3.562 ms; layout1 52.492/52.430 ms and 4.119 ms. Layout0 was retained.
- RTX full correctness: V1.5 reports 37,603,084,776 intermediate comparisons with zero mismatch for H/S + GPU features; WTA 18,180 crafted pixels; final 140 Q4/LR/depth files exact. Streaming T64 Ring had 37,599,100,299 intermediate comparisons and zero mismatch.
- Historic RTX BT/Block standalone tile/layout/WG results are in `v1.2/results`, `v1.3/results`, `v1.5/results`, and the corresponding `OPENCL_BT.md` / `OPENCL_BLOCK.md` reports.

## New AI1 data and current validity

`AI1/results/intel-cost-sweep.csv` contains the initial Intel UHD OpenClCost sweep. BT-only rows completed; the Block matrix was stopped at tile=1 after that setting proved disproportionately slow. This sweep may overlap another SGBM process and is retained as exploratory only, not used to select winners. `AI1/results/baseline-intel-gpustream-t256-wg64.*` is an intentionally aborted 525-frame run after a concurrent SGM-path benchmark appeared. Its empty CSV is not a valid benchmark. RTX single-pass A/B (`rtx-*-ab10.json`) shows BT4 and Block4 changes within a few percent and WTA4 is slower; all four cases used only 3 warmups and 10 measured frames, so none is accepted as a winner.

Intel UHD baseline correctness completed: 20 synthetic raw/Block/feature cases plus hover35 both directions, 0 mismatch. Full streaming SGM validation on Intel completed 32 synthetic cases and hover35 both directions, 37,599,100,299 exact comparisons, 0 mismatch. Intel WTA crafted test passed 18,180 pixels. See `AI1/results/intel-bt4-block4-correctness.log` for candidate verification when complete.

Fresh, uncontended Intel performance measurements and candidate comparisons are pending. No new local performance result is claimed from a concurrent run.
