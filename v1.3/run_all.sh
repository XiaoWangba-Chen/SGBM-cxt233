#!/usr/bin/env bash
set -euo pipefail
# From repository root. Archive results before a repeat run.
cmake -S v1.3/source -B v1.3/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/home/cxt/SB/zjl_uav/.unav-local/sdk
cmake --build v1.3/build -j4
ctest --test-dir v1.3/build --output-on-failure
SGBM_CL_DEVICE=NVIDIA taskset -c 0-11 v1.3/build/sgm_correctness next-20261123/data-hover35 > v1.3/results/sgm-correctness.log 2>&1
SGBM_CL_DEVICE=NVIDIA v1.3/build/wta_correctness > v1.3/results/wta-correctness.log 2>&1
python3 v1.3/run_bench.py tune
python3 v1.3/select.py
python3 v1.3/run_bench.py validate
python3 v1.3/run_bench.py short
python3 v1.3/run_bench.py long
python3 v1.3/final_checks.py
python3 v1.3/audit_results.py
python3 v1.3/generate_reports.py
