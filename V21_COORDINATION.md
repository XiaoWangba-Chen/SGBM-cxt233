# V2.1 Coordination

## Shared source baseline

- Baseline branch: `experiment/rk3576-v2.0-baseline`
- Baseline commit: pending final commit SHA (this file is committed with the baseline).
- Snapshot worktree: `/home/cxt/SB/zjl_uav/sgbm-benchmark-v2.0-baseline`
- Historical V2.0 worktree: `/home/cxt/SB/zjl_uav/sgbm-benchmark-v2.0` (preserved in place, including all dirty/untracked content).
- Old shared history HEAD: `d168b8c6d0c12a1af6f4a22893745ca28e411810`.

## Experiment branches and worktrees

| Owner | Branch | Worktree | Board deployment |
|---|---|---|---|
| AI 1 | `experiment/rk3576-v2.1-cost-wta` | `/home/cxt/SB/zjl_uav/sgbm-benchmark-v2.1-cost-wta` | `/home/hzhy/sgbm-benchmark/rk3576-v2.1-cost-wta/` |
| AI 2 | `experiment/rk3576-v2.1-sgm-path` | `/home/cxt/SB/zjl_uav/sgbm-benchmark-v2.1-sgm-path` | `/home/hzhy/sgbm-benchmark/rk3576-v2.1-sgm-path/` |
| Integration | pending | pending | `/home/hzhy/sgbm-benchmark/rk3576-v2.1-integration/` |
| Historical V2.0 deployment | preserved | n/a | `/home/hzhy/sgbm-benchmark/rk3576-v2.0/` |

AI 2 worktree was found clean at coordination time. AI 2 should inspect status, make a backup commit if any changes appear, then migrate its own branch to the baseline. AI 2 was not modified by the coordinator.

## Board test exclusion lock

All board compute work must hold this same board-local lock through setup, build where applicable, warmup, measurements, and cleanup:

```bash
flock -x /tmp/rk3576-sgbm-benchmark.lock bash ./run_benchmark.sh
```

Shared lock path: `/tmp/rk3576-sgbm-benchmark.lock`. The lock file must be created with permissions usable by both SSH accounts (coordinate a shared group or ACL; do not delete the lock file to unlock). GPU/CPU benchmarks, large correctness runs, board compilation, and CPU/GPU stress runs all require this lock.

SSH attempt to `hzhy@192.168.12.67:22` failed with `kex_exchange_identification: Connection closed by remote host` / `Connection closed by 192.168.12.67 port 22` (exit 255). Therefore board free space, active benchmark processes, lock creation, and account permissions could not be queried; no remote changes were made. When reachable, verify/create it with a shared group or ACL and mode usable by both accounts; do not create a local-host substitute.

## SSH and reproducibility status

- Historical target from V2.0 scripts: `hzhy@192.168.12.67`, default SSH port 22, BatchMode enabled by the recorded MCP probe, temporary ControlPath `/tmp/rk3576-sgbm-mcp-u_zxqpto/ssh-control` (not a persistent SSH configuration).
- Historical commands used SSH MCP with an existing temporary ControlMaster; no durable SSH config/port override is recorded.
- Connectivity/authentication, board free space, running benchmark process state, and lock permissions are unverified. SSH returned `kex_exchange_identification: Connection closed by remote host` (exit 255).
- The source is a **待复现基线 (reproduction-pending baseline)**. `RESULTS.md` records a 70-frame preview at 1931.524 ms (5 warmup frames) with T32/WG16, but source-to-board-binary identity was not established. Do not claim exact binary reproduction or new RK3576 performance until a fresh locked board build/run is recorded.
- Recorded workload parameters include 816x608 Gray8, D128/K5, P1=200/P2=800, cap63, uniqueness10, speckle 100/range2, LR 1.5 px, sample step4, three paths, both stereo sides, hover35 replay. See `RESULTS.md`, `v2.0-tools/run_rk.py`, and `README.txt` for details.
- Dataset and bulky raw results stay in the original V2.0 tree. `data/EXTERNAL_DATASET.txt` and `results-v2.0/EXTERNAL_RESULTS.txt` in this snapshot document source paths and SHA-256 hashes.

## Work allowed now

- Both AIs may inspect and implement their assigned isolated source optimizations from the shared baseline once branch pointers are aligned.
- AI 1 may continue BT, Block, and WTA specialization in its own worktree.
- Local builds and correctness validation are allowed. Board measurements are allowed only with the shared board lock and isolated deployment directories.
- Do not write into the V2.0 board deployment. Keep each build, binary, kernel, and result under its owner's V2.1 directory; datasets may be shared read-only.

## Remaining blockers

- SSH reachability and authentication, board capacity/process state, shared lock permissions, and isolated remote directories have not been checked.
- The 1931.524 ms preview is not proven to match the exact snapshotted source/binary and remains pending reproduction.
- AI 2 must independently migrate after inspecting its current status.
