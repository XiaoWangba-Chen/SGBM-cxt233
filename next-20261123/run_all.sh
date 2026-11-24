#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export SGBM_DATA_DIR="$PWD/data-hover35"
./run_sanitizers.sh > sanitizers-progress.log 2>&1
# Inspection runs are separate from measured groups.
taskset -c 0-3 python3 collect_environment.py > environment-progress.log 2>&1
python3 - <<'PY'
import shlex,subprocess
from pathlib import Path
cmd=['g++','-std=c++17','-O3','-g','-I../vendor/vio/include','-I../vendor/eigen3','-I../sdk-install/include','-Isource','-I..','effects.cpp','build-combined/libcustom_sgbm.a',*shlex.split(subprocess.check_output(['pkg-config','--cflags','--libs','opencv4'],text=True)),'-pthread','-o','effects']
Path('effects-build-command.txt').write_text(shlex.join(cmd))
subprocess.run(cmd,check=True)
PY
# No compiler or correctness jobs run alongside the performance suites.
for suite in diagnose fair; do
    taskset -c 0-3 python3 run_experiments.py "$suite" > "$suite-hover-progress.log" 2>&1
done
taskset -c 0-3 python3 run_experiments.py candidates base bt16 cache fuse window combined > candidates-progress.log 2>&1
taskset -c 0-3 python3 run_experiments.py chosen combined > chosen-progress.log 2>&1
SGBM_DATA_DIR="$PWD/data-hover497" taskset -c 0-3 python3 run_experiments.py hover497 > hover497-progress.log 2>&1
# Full-image reference validation uses the SAME binaries as the timings.
taskset -c 0-3 python3 run_experiments.py verify base bt16 cache fuse window combined > verify-progress.log 2>&1
for spec in '1 128' '1 96' '1 64' '0.5 128' '0.5 64'; do
    read -r scale disparity <<< "$spec"
    taskset -c 4-7 ./effects data-hover35 "effects-s$scale-d$disparity" "$scale" "$disparity"
done
echo 'ALL_SUITES_COMPLETE'
