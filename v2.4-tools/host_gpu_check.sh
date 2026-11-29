#!/usr/bin/env bash
# Resolve worktree dynamically from script location (never hardcode original checkout).
# No sudo, no SSH, no target-board connection.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
sgbm_checkout="$(cd "$script_dir/.." && pwd -P)"
cd "$sgbm_checkout"

results_root="${SGBM_RESULTS_ROOT:-$sgbm_checkout/experiment-build/v2.4-ai2-results}"
mkdir -p "$results_root/gpu-environment-check"

sgbm_host_log="$results_root/gpu-environment-check/host-gpu-$(date +%Y%m%d-%H%M%S)-$$.json"
python3 "$sgbm_checkout/v2.4-tools/diagnose_gpu.py" --output "$sgbm_host_log"

# Require both actual GPUs (RTX 4060 and Intel UHD) to be enumerated.
python3 - "$sgbm_host_log" <<'PY'
import json, sys
x = json.load(open(sys.argv[1]))
names = {
    d['name']
    for lib in x.get('opencl_loaders', [])
    for p in lib.get('platforms', [])
    for d in p.get('gpu_devices', [])
    if isinstance(d.get('name'), str)
}
print('OpenCL GPU names:', sorted(names))
if not any('RTX 4060' in name for name in names) or not any('Intel' in name and 'UHD' in name for name in names):
    raise SystemExit(
        'Both RTX 4060 and Intel UHD must be visible. Stopping here; no SGBM test was started.'
    )
PY

sgbm_cpu_set="${SGBM_TEST_AFFINITY:-0-11}"
taskset -c "$sgbm_cpu_set" true

target_bin="$sgbm_checkout/experiment-build/host-v24/custom_benchmark"
test -x "$target_bin"
resolved_bin="$(readlink -f "$target_bin")"
printf 'Resolved worktree: %s\n' "$sgbm_checkout"
printf 'Resolved benchmark binary: %s (%s)\n' "$resolved_bin" "$(sha256sum "$resolved_bin" | awk '{print $1}')"

# Runner acquires /tmp/sgbm-local-benchmark.lock itself; never wrap it in an outer flock.
python3 "$sgbm_checkout/v2.4-tools/run_v24.py" verify \
    --results-root "$results_root" \
    --devices RTX Intel \
    --affinity "$sgbm_cpu_set" "$@"

printf '%s\n' 'Existing GPU matrix finished (GPU_VERIFY_MATRIX.json only).'
printf '%s\n' 'Full GPU acceptance (GPU_ACCEPTANCE.json) requires AI1 fault/lifecycle evidence + V2.3 cross-check via ai2_campaign.py certify-acceptance.'
