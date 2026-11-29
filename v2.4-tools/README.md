# V2.4 local verification

Run commands from the V2.4 checkout. No command here connects to RK3576.
Build settings and test scope are in V24_INTEGRATION.md and V24_CORRECTNESS.md.

1. Clean Release build all targets.
2. Run CTest with V24_SPECKLE_OPT=0, then 1 under the global flock.
3. `python3 v2.4-tools/verify_cpu.py` checks existing independent 140-file golden; does not grant GPU acceptance.
4. Build/run the three CPU tests with ASan+UBSan as described in the report.
5. On a GPU-visible host, `python3 v2.4-tools/run_v24.py verify --affinity <same-host-cpu-set>`.
6. Only after GPU verification: screen, formal, final and tiles phases. Choose final candidates from real short/formal evidence.

The shared lock is /tmp/sgbm-local-benchmark.lock. GPU verify must run for both RTX and Intel before claiming both devices accepted. Performance gate binds the benchmark binary SHA256 and devices. Run folders are immutable: existing names cause a failure; preserve them or use a separate result root for a new campaign.

`paced` is only the historical serial paced feed; it is NOT asynchronous product fixed-rate acceptance. Independent producer testing remains outstanding. `host_overlap_ms` is a host interval proxy, NOT hardware GPU overlap.

Each performance run records exact command/environment, raw CSV, stderr, /usr/bin/time -v, process inventory, periodic host telemetry, child smaps_rollup/status and a smaps sample. Peak PSS is only sampled; do not claim an exact peak. Absence of a known competitor in ps does not prove an idle GPU or locked clocks.

All new switches default off. V24_SPECKLE_OPT and V24_CPU_GPU_OVERLAP are independent runtime options; retain the V23 J8 GPU settings for P0–P3. No GPU V2.4 result exists in this delivery.
