set -eu
unset SGBM_PAIR_COST_REUSE SGBM_UD_WTA_V2 SGBM_PAIR_CONTROL SGBM_PAIR_AUDIT SGBM_Q4_DIR SGBM_REFERENCE_DIR
cd "$(dirname "$0")"
R=../rk3576-short-20261215
source "$R/explore/C0.env"
export SGBM_CL_DEVICE=NVIDIA SGBM_SGM_FUSE_WTA=0 ACE_UNAV_TRACE=summary
unset SGBM_Q4_DIR SGBM_REFERENCE_DIR
for key in SGBM_PAIR_COST_REUSE SGBM_UD_WTA_V2;do
 if env "$key=1" build/custom_benchmark "$R/screen" 4 1 0 1 128 gpu_stream 3 0 >"$key.reject.csv" 2>"$key.reject.log";then exit 1;fi
 grep -q "custom_processing_failure detail=.*requires" "$key.reject.log"
 tail -5 "$key.reject.log"
done
