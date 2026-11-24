#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
SRC=$ROOT/next-20261123/source
SDK=/home/cxt/SB/zjl_uav/.unav-local/sdk
BUILD=$ROOT/experiment-build
cmake -S "$SRC" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$SDK" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build "$BUILD" --target custom_benchmark -j4
