#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export LSAN_OPTIONS="suppressions=$PWD/tbb-lsan.supp:print_suppressions=1"
for candidate in base combined; do
    definitions=''
    if [ "$candidate" = combined ]; then definitions='SGM_NEON_BT16=1;SGM_OPT_CACHE_MIN=1;SGM_OPT_FUSE=1'; fi
    cmake -S source -B "build-asan-$candidate" -DCMAKE_BUILD_TYPE=Debug -DCMAKE_PREFIX_PATH="$PWD/../sdk-install" -DCMAKE_CXX_FLAGS='-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer' "-DSGM_EXPERIMENT=$definitions" > "configure-asan-$candidate.log" 2>&1
    cmake --build "build-asan-$candidate" -j2 > "build-asan-$candidate.log" 2>&1
    ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 taskset -c 4-7 ctest --test-dir "build-asan-$candidate" --output-on-failure > "tests-asan-$candidate.log" 2>&1
    for mode in 0 1 2; do
        ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ACE_UNAV_TRACE=summary taskset -c 4-7 "build-asan-$candidate/custom_benchmark" data-hover35 1 0.5 1 2 64 neon 3 "$mode" > "pipeline-asan-$candidate-m$mode.csv" 2> "pipeline-asan-$candidate-m$mode.log"
    done
    echo "ASan/UBSan passed $candidate"
done
