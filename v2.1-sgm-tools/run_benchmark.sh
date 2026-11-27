#!/usr/bin/env bash
# RK3576 AI 2 SGM Path Optimization Benchmark & Correctness Entrypoint
# Strictly serializes with AI 1 via /tmp/rk3576-sgbm-benchmark.lock and writes ONLY to
# /home/hzhy/sgbm-benchmark/rk3576-v2.1-sgm-path/ (preserving V2.0 and AI 1 deployments).
#
# Recommended board invocation:
#   flock -x /tmp/rk3576-sgbm-benchmark.lock bash ./v2.1-sgm-tools/run_benchmark.sh
set -euo pipefail

LOCK_FILE="/tmp/rk3576-sgbm-benchmark.lock"
if [[ "${SGM_V21_LOCK_HELD:-0}" != "1" ]]; then
    umask 000
    touch "${LOCK_FILE}" 2>/dev/null || true
    chmod 0666 "${LOCK_FILE}" 2>/dev/null || true
    export SGM_V21_LOCK_HELD=1
    exec flock -x "${LOCK_FILE}" bash "$0" "$@"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "${SCRIPT_DIR}/rk3576_sgm_suite.py" "$@"
