#!/usr/bin/env bash
# Local GPU locked entrypoint using /tmp/sgbm-local-benchmark.lock
set -euo pipefail
LOCK_FILE="/tmp/sgbm-local-benchmark.lock"
umask 000
touch "${LOCK_FILE}" 2>/dev/null || true
chmod 0666 "${LOCK_FILE}" 2>/dev/null || true
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "${SCRIPT_DIR}/$@"
