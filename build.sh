#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cmake -S vendor/uav_nav -B sdk-build -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=OFF -DCMAKE_INSTALL_PREFIX="$PWD/sdk-install"
cmake --build sdk-build -j4
cmake --install sdk-build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$PWD/sdk-install"
cmake --build build -j4
ACE_UNAV_TRACE=summary ./build/adapter_test
