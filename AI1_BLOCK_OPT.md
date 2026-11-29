# AI 1 Block optimization

## Baseline and candidate

The baseline computes a five-tap horizontal box sum independently per `(row,x,d)`, writes ushort `horizontal`, then computes the vertical five-tap sum into compact ushort or int32 `cost`. Clamp replication at legal x/y borders is part of the contract.

`box_h_vec4` is an opt-in OpenCL C 1.2 candidate. A work-item accumulates four adjacent disparities using byte-vector loads, exact ushort4 sums, and a ushort4 store. It preserves `horizontal` layout and leaves vertical aggregation untouched. Enable with `AI1_BLOCK_VEC4=1`; non-divisible D falls back to scalar.

## Correctness / performance

- The candidate is wired into standalone cost and `OpenClSgm` full-volume aggregation. The streaming ring-buffer path retains `box_h_stream`; the vec4 candidate applies to non-ring streaming and full-volume execution. It remains opt-in.
- Synthetic CPU/reference comparisons passed on Intel UHD and RTX 4060. Intel full streaming hover35 with BT4 and Block4 enabled passed 37,599,100,299 exact intermediate/Q4 comparisons with 0 mismatch.
- Combined BT4+Block4+WTA4 also passed RTX full streaming hover35 exactness (37,599,100,299 comparisons, 0 mismatch).
- RTX 4060 long A/B (50 warmups + 525 frames): Block Event median improved 5.271→3.491 ms; end-to-end median/p95 improved 48.700/50.075→46.875/48.609 ms. Buffer size (552,568,336 bytes) and launch count (14) were unchanged. Intel performance A/B remains outstanding because concurrent AI2 activity invalidated the short run. It does not remove `raw`, `horizontal`, or `cost` buffers. A future BT/Block fusion candidate must separately account for recomputation versus saved raw-volume traffic.
