# V2.4 local verification

Run commands from the V2.4 checkout. No command here connects to RK3576.
Build settings and test scope are in V24_INTEGRATION.md and V24_CORRECTNESS.md.

1. Clean Release build all targets.
2. Run CTest with V24_SPECKLE_OPT=0, then 1 under the global flock.
3. `python3 v2.4-tools/verify_cpu.py` checks existing independent 140-file golden; does not grant GPU acceptance.
4. Build/run the three CPU tests with ASan+UBSan as described in the report.
5. On a GPU-visible host, `python3 v2.4-tools/run_v24.py verify --affinity <same-host-cpu-set>`.
6. The existing verify matrix now writes GPU_VERIFY_MATRIX.json only, with full_acceptance=false. Add and run real GPU fault/lifecycle cases before full GPU_ACCEPTANCE.json can be generated. Screen/formal/final/tiles remain gated until then.

The shared lock is /tmp/sgbm-local-benchmark.lock. Run the existing matrix for both RTX and Intel, and keep matrix coverage distinct from full acceptance. Performance gate binds the benchmark binary SHA256 and devices. Run folders are immutable: existing names cause a failure; preserve them or use a separate result root for a new campaign.

`paced` is only the historical serial paced feed; it is NOT asynchronous product fixed-rate acceptance. Independent producer testing remains outstanding. `host_overlap_ms` is a host interval proxy, NOT hardware GPU overlap.

Each performance run records exact command/environment, raw CSV, stderr, /usr/bin/time -v, process inventory, periodic host telemetry, child smaps_rollup/status and a smaps sample. Peak PSS is only sampled; do not claim an exact peak. Absence of a known competitor in ps does not prove an idle GPU or locked clocks.

All new switches default off. V24_SPECKLE_OPT and V24_CPU_GPU_OVERLAP are independent runtime options; retain the V23 J8 GPU settings for P0–P3. No GPU V2.4 result exists in this delivery.

## Current device isolation

Read V24_RESULTS.md first. On the regular local host terminal, run:

```bash
bash /home/cxt/SB/zjl_uav/sgbm-benchmark-v2.4-pipeline/v2.4-tools/host_gpu_check.sh
```

The script records read-only diagnostics with a new timestamp; it runs the existing GPU matrix only if RTX 4060 and Intel UHD are both enumerated. Do not double-wrap the runner in the same flock. No GPU benchmark was run in the sandbox during this follow-up; CPU experiments were not repeated. A successful matrix is not full exception/lifecycle acceptance. Do not create an acceptance marker manually or use paced as independent-producer testing.

## Resume an interrupted correctness matrix

```bash
cd /home/cxt/SB/zjl_uav/sgbm-benchmark-v2.4-pipeline
python3 -u v2.4-tools/run_v24.py verify --devices RTX Intel --affinity 0-11 --resume
```

The host wrapper also accepts `--resume`. The runner prints LOCK/START/end status and a RUNNING log-tail heartbeat every ten seconds. It skips only matching successful runs; target hashes are checked for new records. Legacy feature/WTA records additionally require matching benchmark/source identities and unchanged executable mtime. Nonmatching/incomplete attempts move to runs-interrupted and are retried, preserving raw evidence. Ctrl-C/timeout clean the whole child process group and persist status. `--resume` is forbidden for performance phases; those cannot combine partial campaigns. No output from a redirected test before its PASS line implies neither a hang nor failure.
