# Audited V2.0 snapshot manifest

- Source: `/home/cxt/SB/zjl_uav/sgbm-benchmark-v2.0`, branch `experiment/rk3576-v2.0`, old HEAD `d168b8c6d0c12a1af6f4a22893745ca28e411810`.
- Source worktree was left untouched. Its complete dirty/untracked status and submodule modifications were inspected before copying.
- Snapshot contains the V2.0 modified reports, CMake/build configuration, `custom/` CPU/OpenCL implementation, V1.2–V1.6/1.7 experiment source trees, OpenCL kernels, correctness and benchmark tools, porting/evidence documents, and necessary scripts.
- Build directories and generated q4 image/depth outputs are excluded. The source working copy has replay datasets at `data/`, `next-20261123/data-hover35/`, and `next-20261123/data-hover497/`. They remain in the original V2.0 tree and are excluded from the snapshot. The historic repository HEAD also tracked two hover dataset copies; those are omitted from the baseline commit to avoid adding binary datasets. Their source paths and tree hashes are recorded in `data/EXTERNAL_DATASET.txt`.
- Large raw V2.0 result archive remains in `/home/cxt/SB/zjl_uav/sgbm-benchmark-v2.0/results-v2.0` (151 MiB). Per-file SHA-256 manifest is included at `results-v2.0/EXTERNAL_RESULTS.txt`.
- Input pair list SHA-256: `81a99a5c8a1eb5a8902b61fe0c2a51990153703ad0c42e2892c3f2e5d1ebbce5` (`data/pairs.txt` in the original V2.0 tree).
- Preview JSON SHA-256: `8bb76193684d48c0bfb72bf943af371fc3f3a3ae70f92c0b3a39a3271efe4e77` (`results-v2.0/remote/priority-gpu-preview.json` in the original tree).
- The 1931.524 ms record is a 70-frame preview, not the 525-frame formal run. Snapshotted source and board binary identity cannot be proven from current records; baseline status is reproduction-pending.
