# V2.4 Local Acceptance & Performance Harness (AI2 Acceptance Worktree)

All commands resolve paths dynamically from the current worktree (`v2.4-tools/` and `v2.4-ai2-tools/`).
No script connects to RK3576 or invokes SSH.

## Key Tooling Guarantees

1. **Dynamic Worktree & Binary Fingerprinting**:
   - `v2.4-tools/host_gpu_check.sh`, `v2.4-tools/run_v24.py`, `v2.4-ai2-tools/ai2_common.py`, and `v2.4-ai2-tools/ai2_campaign.py` resolve all paths from the current checkout and record the resolved executable path (`realpath`), SHA256, `git_head`, dirty check, production source/kernel SHA256s, and `CMakeCache.txt`.
2. **Two-Tier GPU Gate (`GPU_VERIFY_MATRIX.json` vs `GPU_ACCEPTANCE.json`)**:
   - `verify` / `verify-matrix` writes `GPU_VERIFY_MATRIX.json` (`full_acceptance: false`) only.
   - `GPU_ACCEPTANCE.json` is generated **only** by `v2.4-ai2-tools/ai2_campaign.py certify-acceptance` after verifying:
     1. Clean production tree at integrated commit `G` and matching binary hashes,
     2. Standard GPU matrix (`GPU_VERIFY_MATRIX.json`) with verified runtime active configs (`v24_active_config` + `v23_active_config`),
     3. AI1 GPU fault injection, worker exception, and overlap adapter lifecycle/resolution evidence + AI2 independent reruns,
     4. Independent clean-built V2.3 (`3035646`) binary golden & per-frame equivalence (`V23_CROSSCHECK.json`),
     5. Host OpenCL device/driver diagnostic JSON.
   - Supplemental configurations (`T16`, `T64`, `Intel J5`) outside `accepted_config_tuples` are blocked until verified via `verify-extra-configs`.
3. **140-File Golden Identity & Read-Only Guard**:
   - Verifies the exact 140 expected filenames (`frame0..34-{side0.png,side1.png,lr.png,depth.bin}`), byte sizes, and canonical SHA256s (`v2.4-ai2-tools/golden_manifest_v23_scalar.json`) before and after every golden run, using read-only permissions (`0444`/`0555`) to forbid missing-file auto-generation.
4. **Continuous-Lock Paired ABBA & Self-Deadlock Protection**:
   - `BenchmarkLock` (`/tmp/sgbm-local-benchmark.lock`) is re-entrant within the runner so 4-leg `ABBA` blocks hold exclusive GPU ownership continuously across `A1 -> B1 -> B2 -> A2` without self-locking inner calls, and detects ancestor lock holders to prevent outer-wrapper self-deadlocks.
   - Every run captures pre/post contention (`ps`, `/proc/*/fd` GPU node holders, `nvidia-smi` compute apps, `/proc/loadavg`, `/proc/stat` host CPU busy %) and periodic telemetry.
5. **Verified-PID Resource & Phase Profiling**:
   - Descendant `/proc/<pid>/exe` is verified against the resolved benchmark binary before sampling `smaps_rollup`, `status`, and `smaps`.
   - Separates initialization (`preload` + `configure`), warmup, steady-state measured frames, and teardown.
6. **Independent `steady_clock` Fixed-Rate Producer (`v2.4-ai2-tools/fixed_rate_benchmark.cpp`)**:
   - Feeds `StereoDepthAdapter::submit` on an absolute `steady_clock` schedule without waiting for output completion, preserving single-slot `pending_` replacement semantics and verifying full supply/overwrite/produce conservation.
   - `run_v24.py paced` is retained strictly as a legacy serial-paced diagnostic label and never used as asynchronous fixed-rate acceptance.
