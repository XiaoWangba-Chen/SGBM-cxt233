#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 )); then
    echo "Usage: $0 N3|N4|G2|C3|C2 BUILD_DIR [CMake options...]" >&2
    exit 2
fi
root="$(cd "$(dirname "$0")/.." && pwd)"
group="$1"
build_dir="$2"
shift 2

common='SGM_NEON_BT16=1;SGM_OPT_WINDOW=1;SGM_OPT_CACHE_MIN=1;SGM_OPT_FUSE=1;SGM_PATH3=1;SGM_RING16=1;SGM_NEON_NARROW_WINDOW=1'
n4=';SGM_NEON_PATH_SLIDE=1;SGM_CL_UD_NEIGHBOR_LOCAL=1'
case "$group" in
    N3) extra='' ;;
    N4) extra="$n4" ;;
    G2) extra="$n4;SGM_CL_BOX_V_VEC4=1" ;;
    C3) extra="$n4;SGM_CL_BOX_V_VEC4=1;SGM_NEON_RAW8_WINDOW=1" ;;
    C2) extra="$n4;SGM_NEON_FINAL_ARGMIN=1" ;;
    *) echo "Unknown group: $group" >&2; exit 2 ;;
esac
cmake -S "$root/v1.5/source" -B "$build_dir" "$@" \
    -DCMAKE_BUILD_TYPE=Release \
    -DSGBM_V14_SHARE_WORKSPACE=ON \
    -DSGBM_V14_REUSE_BT_SCRATCH=OFF \
    -DSGBM_V15_REUSE_HORIZONTAL_S=ON \
    -DSGBM_V15_REUSE_GPU_FEATURES=ON \
    -DSGBM_V15_SHARE_CONTEXT=ON \
    "-DSGM_EXPERIMENT=${common}${extra}"
targets=(custom_benchmark custom_sgbm_test speckle_equivalence pipeline_correctness dual_gpu)
if [[ "$(uname -m)" == aarch64 || "$(uname -m)" == arm64 ]] ||
   [[ -f "$root/v1.5/source/.simde-desktop" ]]; then
    targets+=(custom_sgbm_neon_test)
fi
cmake --build "$build_dir" -j "${JOBS:-2}" --target "${targets[@]}"
(
    cd "$build_dir"
    sha256sum "${targets[@]}" > binaries.sha256
)
