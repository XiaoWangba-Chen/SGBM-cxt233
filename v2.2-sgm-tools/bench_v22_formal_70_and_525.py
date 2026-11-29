#!/usr/bin/env python3
"""V2.2 Locked 5+70 Formal Verification & 50+525 Final Long-Sequence Retest (RTX 4060 & Intel UHD)."""
import json
import sys
from v22_common import (
    CAND_A_V21,
    CAND_B1,
    CAND_B_V21,
    CAND_C_V21,
    OUT_ROOT,
    run_gpu_benchmark,
)

FORMAL_DIR = OUT_ROOT / "formal-70-and-525"


def run_formal_70():
    cand_a_v22 = {**CAND_A_V21, "SGBM_SGM_COALESCED_SUB8": 2, "SGBM_SGM_HOST_OPT": 1}
    cand_b_v22 = {**CAND_B_V21, "SGBM_SGM_HOST_OPT": 1}
    cand_c_v22 = {**CAND_C_V21, "SGBM_SGM_COALESCED_SUB8": 1, "SGBM_SGM_PREFETCH_C": 2, "SGBM_SGM_HOST_OPT": 1}

    rtx_suite = [
        ("V20-B1-T32", 32, True, CAND_B1),
        ("V21-CandA-T32", 32, True, CAND_A_V21),
        ("V21-CandB-T32", 32, True, CAND_B_V21),
        ("V21-CandC-T32", 32, True, CAND_C_V21),
        ("V22-CandA-A1-T32", 32, True, {**cand_a_v22, "SGBM_SGM_FUSE_WTA": 1}),
        ("V22-CandB-A1-T32", 32, True, {**cand_b_v22, "SGBM_SGM_FUSE_WTA": 1}),
        ("V22-CandC-A1-T32", 32, True, {**cand_c_v22, "SGBM_SGM_FUSE_WTA": 1}),
        ("V22-CandC-A2-T32", 32, True, {**cand_c_v22, "SGBM_SGM_FUSE_WTA": 2}),
        ("V22-CandC-A3-T32", 32, True, {**cand_c_v22, "SGBM_SGM_FUSE_WTA": 3}),
        ("V22-CandC-A1-T16", 16, True, {**cand_c_v22, "SGBM_SGM_FUSE_WTA": 1}),
        ("V22-CandA-A1-T64", 64, True, {**cand_a_v22, "SGBM_SGM_FUSE_WTA": 1}),
        ("V22-CandB-A1-T64", 64, True, {**cand_b_v22, "SGBM_SGM_FUSE_WTA": 1}),
        ("V22-CandC-A1-T64", 64, True, {**cand_c_v22, "SGBM_SGM_FUSE_WTA": 1}),
        ("V22-CandC-A1-T32-Prod", 32, False, {**cand_c_v22, "SGBM_SGM_FUSE_WTA": 1}),
        ("V22-CandC-A1-T64-Prod", 64, False, {**cand_c_v22, "SGBM_SGM_FUSE_WTA": 1}),
    ]
    intel_suite = [
        ("V20-B1-T32", 32, True, CAND_B1),
        ("V21-CandA-T32", 32, True, CAND_A_V21),
        ("V21-CandB-T32", 32, True, CAND_B_V21),
        ("V21-CandC-T32", 32, True, CAND_C_V21),
        ("V22-CandC-A1-T16", 16, True, {**cand_c_v22, "SGBM_SGM_FUSE_WTA": 1}),
        ("V22-CandA-A1-T32", 32, True, {**cand_a_v22, "SGBM_SGM_FUSE_WTA": 1}),
        ("V22-CandB-A1-T32", 32, True, {**cand_b_v22, "SGBM_SGM_FUSE_WTA": 1}),
        ("V22-CandC-A1-T32", 32, True, {**cand_c_v22, "SGBM_SGM_FUSE_WTA": 1}),
        ("V22-CandC-A2-T32", 32, True, {**cand_c_v22, "SGBM_SGM_FUSE_WTA": 2}),
        ("V22-CandC-A3-T32", 32, True, {**cand_c_v22, "SGBM_SGM_FUSE_WTA": 3}),
        ("V22-CandB-A1-T64", 64, True, {**cand_b_v22, "SGBM_SGM_FUSE_WTA": 1}),
        ("V22-CandC-A1-T64", 64, True, {**cand_c_v22, "SGBM_SGM_FUSE_WTA": 1}),
        ("V22-CandC-A1-T32-Prod", 32, False, {**cand_c_v22, "SGBM_SGM_FUSE_WTA": 1}),
        ("V22-CandC-A1-T64-Prod", 64, False, {**cand_c_v22, "SGBM_SGM_FUSE_WTA": 1}),
    ]
    out = []
    for dev, suite in [("RTX", rtx_suite), ("Intel", intel_suite)]:
        for label, tile, prof, cfg in suite:
            rec = run_gpu_benchmark(
                dev, label, cfg, tile=tile, frames=70, warmup=5,
                profile_on=prof, timeline_trace=prof, save_raw_dir=FORMAL_DIR / "formal70"
            )
            print(
                f"[Formal 5+70 {dev:5s}] {label:24s} | proc={rec['processing_ms']['mean']:7.2f} "
                f"(p50={rec['processing_ms']['p50']:7.2f}, p95={rec['processing_ms']['p95']:7.2f}) "
                f"cpu={rec['cpu_ms']['mean']:6.2f} SGM+WTA={rec['sgm_plus_wta_ms']:6.2f}",
                flush=True,
            )
            out.append(rec)
            (FORMAL_DIR / "formal_5plus70_partial.json").write_text(json.dumps(out, indent=2))
    return out


def run_final_525():
    cand_a_v22 = {**CAND_A_V21, "SGBM_SGM_COALESCED_SUB8": 2, "SGBM_SGM_HOST_OPT": 1}
    cand_b_v22 = {**CAND_B_V21, "SGBM_SGM_HOST_OPT": 1}
    cand_c_v22 = {**CAND_C_V21, "SGBM_SGM_COALESCED_SUB8": 1, "SGBM_SGM_PREFETCH_C": 2, "SGBM_SGM_HOST_OPT": 1}

    rtx_suite = [
        ("Final525-V20-B1-T32", 32, True, CAND_B1),
        ("Final525-V21-CandB-T32", 32, True, CAND_B_V21),
        ("Final525-V21-CandC-T32", 32, True, CAND_C_V21),
        ("Final525-V22-CandA-A1-T32", 32, True, {**cand_a_v22, "SGBM_SGM_FUSE_WTA": 1}),
        ("Final525-V22-CandB-A1-T32", 32, True, {**cand_b_v22, "SGBM_SGM_FUSE_WTA": 1}),
        ("Final525-V22-CandC-A1-T32", 32, True, {**cand_c_v22, "SGBM_SGM_FUSE_WTA": 1}),
        ("Final525-V22-CandC-A2-T32", 32, True, {**cand_c_v22, "SGBM_SGM_FUSE_WTA": 2}),
        ("Final525-V22-CandC-A1-T64", 64, True, {**cand_c_v22, "SGBM_SGM_FUSE_WTA": 1}),
        ("Final525-V22-CandC-A1-T64-Prod", 64, False, {**cand_c_v22, "SGBM_SGM_FUSE_WTA": 1}),
    ]
    intel_suite = [
        ("Final525-V20-B1-T32", 32, True, CAND_B1),
        ("Final525-V22-CandC-A1-T32", 32, True, {**cand_c_v22, "SGBM_SGM_FUSE_WTA": 1}),
        ("Final525-V22-CandC-A1-T64-Prod", 64, False, {**cand_c_v22, "SGBM_SGM_FUSE_WTA": 1}),
    ]
    out = []
    for dev, suite in [("RTX", rtx_suite), ("Intel", intel_suite)]:
        for label, tile, prof, cfg in suite:
            rec = run_gpu_benchmark(
                dev, label, cfg, tile=tile, frames=525, warmup=50,
                profile_on=prof, timeline_trace=prof, save_raw_dir=FORMAL_DIR / "final525"
            )
            print(
                f"[Final 50+525 {dev:5s}] {label:30s} | proc={rec['processing_ms']['mean']:7.2f} "
                f"(p50={rec['processing_ms']['p50']:7.2f}, p95={rec['processing_ms']['p95']:7.2f}) "
                f"cpu={rec['cpu_ms']['mean']:6.2f} SGM+WTA={rec['sgm_plus_wta_ms']:6.2f}",
                flush=True,
            )
            out.append(rec)
            (FORMAL_DIR / "final_50plus525_partial.json").write_text(json.dumps(out, indent=2))
    return out


def main():
    FORMAL_DIR.mkdir(parents=True, exist_ok=True)
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "70"):
        f70 = run_formal_70()
        (FORMAL_DIR / "formal_5plus70.json").write_text(json.dumps(f70, indent=2))
    if mode in ("all", "525"):
        f525 = run_final_525()
        (FORMAL_DIR / "final_50plus525.json").write_text(json.dumps(f525, indent=2))
    print(f"FORMAL SUITE ({mode}) COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
