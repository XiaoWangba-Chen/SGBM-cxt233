set -eux
E=$(cd "$(dirname "$0")" && pwd)
cd "$E/../sgbm-benchmark-v2.4-ai2-acceptance"
bash "$E/build.sh" "$E/../.unav-local/sdk/lib/cmake/uav_nav"
cmake --build "$E/build" -j6 --target dual_cpu dual_gpu ai1_adapter_safety ai1_gpu_safety pipeline_correctness ai1_worker_safety wta_correctness custom_sgbm_test speckle_equivalence
python3 "$E/audit_build.py"
