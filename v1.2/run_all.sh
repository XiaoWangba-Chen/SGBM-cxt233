#!/usr/bin/env bash
# Run from the workspace, writing tracked results. Archive results/ before repeating.
set -euo pipefail
cd "$(dirname "$0")/.."
cmake -S v1.2/source -B v1.2/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/home/cxt/SB/zjl_uav/.unav-local/sdk -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build v1.2/build -j4
ctest --test-dir v1.2/build --output-on-failure > v1.2/results/cpu-tests-final.log
export SGBM_CL_DEVICE="${SGBM_CL_DEVICE:-NVIDIA}"
v1.2/build/opencl_correctness next-20261123/data-hover35 > v1.2/results/correctness-rerun.log 2>&1
g++ -std=c++17 -O3 -DNDEBUG v1.2/transfer.cpp -lOpenCL -o v1.2/build/transfer
v1.2/build/transfer > v1.2/results/transfer.csv
v1.2/build/opencl_sweep next-20261123/data-hover35 > v1.2/results/sweep.csv
v1.2/build/upload_bench next-20261123/data-hover35 > v1.2/results/upload.csv
python3 v1.2/run_bench.py validate
python3 v1.2/run_bench.py short
python3 v1.2/run_final_tuning.py
python3 v1.2/select.py
python3 v1.2/run_bench.py long
python3 v1.2/post_bench.py
python3 v1.2/q4_summary.py
python3 v1.2/plot_results.py
python3 v1.2/generate_reports.py
