#!/usr/bin/env bash
# Run in a regular terminal on this local workstation. No sudo or SSH.
set -euo pipefail
sgbm_checkout=/home/cxt/SB/zjl_uav/sgbm-benchmark-v2.4-pipeline
cd "$sgbm_checkout"
sgbm_host_log="experiment-build/v2.4-results/host-gpu-$(date +%Y%m%d-%H%M%S).json"
python3 v2.4-tools/diagnose_gpu.py --output "$sgbm_host_log"
# A diagnostic exit status alone is not enough: require both actual GPUs.
python3 - "$sgbm_host_log" <<'PY'
import json,sys
x=json.load(open(sys.argv[1]));names={d['name'] for lib in x['opencl_loaders'] for p in lib.get('platforms',[]) for d in p.get('gpu_devices',[]) if isinstance(d.get('name'),str)}
print('OpenCL GPU names:',sorted(names))
if not any('RTX 4060' in name for name in names) or not any('Intel' in name and 'UHD' in name for name in names):
    raise SystemExit('Both RTX 4060 and Intel UHD must be visible. Stop here; no SGBM test was started. Inspect host diagnostic JSON.')
PY
# Keep the same explicit CPU set in every future A/B. Override only as a whole campaign.
sgbm_cpu_set="${SGBM_TEST_AFFINITY:-0-11}"
taskset -c "$sgbm_cpu_set" true
test -x experiment-build/host-v24/custom_benchmark
# Runner acquires /tmp/sgbm-local-benchmark.lock itself; do not wrap it in another flock.
python3 v2.4-tools/run_v24.py verify --devices RTX Intel --affinity "$sgbm_cpu_set" "$@"
printf '%s\n' 'Existing GPU matrix finished. Full GPU exception/lifecycle acceptance is still required.'
printf '%s\n' 'Do not create GPU_ACCEPTANCE.json by hand or begin formal performance acceptance.'
