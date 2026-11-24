#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
# Build only while no timed benchmark is active. Keep identical flags except named ablations.
for candidate in base bt16 cache fuse window combined; do
    definitions=''
    case "$candidate" in
      bt16) definitions='SGM_NEON_BT16=1';;
      cache) definitions='SGM_OPT_CACHE_MIN=1';;
      fuse) definitions='SGM_OPT_FUSE=1';;
      window) definitions='SGM_NEON_WINDOW=1';;
      combined) definitions='SGM_NEON_BT16=1;SGM_OPT_CACHE_MIN=1;SGM_OPT_FUSE=1';;
    esac
    cmake -S source -B "build-$candidate" -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$PWD/../sdk-install" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON "-DSGM_EXPERIMENT=$definitions" > "configure-$candidate.log" 2>&1
    cmake --build "build-$candidate" -j2 > "build-$candidate.log" 2>&1
    taskset -c 4-7 ctest --test-dir "build-$candidate" --output-on-failure > "tests-$candidate.log" 2>&1
    taskset -c 4-7 "build-$candidate/sgm_micro" > "micro-$candidate.csv"
    echo "built and tested $candidate"
done
