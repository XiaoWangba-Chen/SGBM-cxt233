set -eu
unset SGBM_PAIR_COST_REUSE SGBM_UD_WTA_V2 SGBM_PAIR_CONTROL SGBM_PAIR_AUDIT SGBM_Q4_DIR SGBM_REFERENCE_DIR
cd "$(dirname "$0")"
source ../rk3576-short-20261215/explore/C0.env
export SGBM_CL_DEVICE=NVIDIA
ctest --test-dir build -V
build/wta_correctness
SGBM_UD_WTA_V2=1 build/ai1_gpu_safety fast-wait
for i in left right worker;do
 SGBM_UD_WTA_V2=1 SGBM_PAIR_COST_REUSE=1 timeout 15 build/ai1_adapter_safety "$i" ../rk3576-short-20261215/screen
done
