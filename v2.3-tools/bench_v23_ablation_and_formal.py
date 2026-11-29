#!/usr/bin/env python3
"""V2.3 Phase A (5+20 Short Screen) and Phase B (5+70 Formal J0-J8 Ablation + Ring=1 vs Ring=0 + Prod vs Profile)."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v23_common import (
    ENV_J0_V20,
    ENV_J1_AI1_ONLY,
    ENV_J2_AI2_ONLY,
    ENV_J3_COOP_WTA,
    ENV_J4_FUSE1,
    ENV_J5_FUSE2,
    ENV_J6_FUSE3,
    ENV_J_SUB8_MODE4,
    ENV_J_SUB16_SAFE,
    OUT_ROOT,
    run_gpu_benchmark,
)

ENV_J7_OMIT_SCRATCH = {**ENV_J4_FUSE1, "SGBM_OMIT_BT_SCRATCH": 1}
ENV_J5_OMIT_REQ = {**ENV_J5_FUSE2, "SGBM_OMIT_BT_SCRATCH": 1}


def fmt(v):
    return f"{v:.3f}" if v is not None else "null"


def run_screen_20():
    out_dir = OUT_ROOT / "screen-20"
    raw_dir = out_dir / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "screen_5plus20.json"
    recs = []

    screen_suite = [
        ("J0_V20_Baseline", ENV_J0_V20, True, True),
        ("J1_AI1_Only", ENV_J1_AI1_ONLY, True, True),
        ("J2_AI2_Only", ENV_J2_AI2_ONLY, True, True),
        ("J3_Joint_CoopWTA4_FUSE0", ENV_J3_COOP_WTA, True, True),
        ("J4_Joint_FullFuse_FUSE1", ENV_J4_FUSE1, True, True),
        ("J5_Joint_GrpSlim_FUSE2", ENV_J5_FUSE2, True, True),
        ("J6_Joint_HybridA3_FUSE3", ENV_J6_FUSE3, True, True),
        ("J7_Joint_FullFuse_OmitScratch", ENV_J7_OMIT_SCRATCH, True, True),
        ("J7b_Joint_GrpSlim_OmitReqGuard", ENV_J5_OMIT_REQ, True, True),
        ("J8_Joint_FullFuse_OmitScratch_Prod", ENV_J7_OMIT_SCRATCH, True, False),
        ("J_Sub16Safe_OmitScratch", ENV_J_SUB16_SAFE, True, True),
        ("J_Sub8Mode4_OmitScratch", ENV_J_SUB8_MODE4, True, True),
    ]

    for dev in ("RTX", "Intel"):
        for idx, (label, env, ring, prof) in enumerate(screen_suite):
            print(f"[Screen 5+20] {dev} {label} (Ring={int(ring)}, Prof={int(prof)}) ...", flush=True)
            r = run_gpu_benchmark(
                device=dev,
                label=label,
                opt_env=env,
                tile=32,
                ring=ring,
                wg=16,
                frames=20,
                warmup=5,
                profile_on=prof,
                timeline_trace=prof,
                keep_kernels=(idx == 0),
                save_raw_dir=raw_dir,
            )
            recs.append(r)
            out_json.write_text(json.dumps(recs, indent=2))
            print(
                f"  -> proc={r['processing_ms']['mean']:.3f}ms (p95={r['processing_ms']['p95']:.3f}) "
                f"cpu={r['cpu_ms']['mean']:.3f}ms cost={fmt(r['cost_total_ms'])} "
                f"sgm+wta={fmt(r['sgm_plus_wta_ms'])} spk={r['speckle_mean_ms']:.3f}ms "
                f"mib={r['device_mib']:.3f} bts={int(r['active_config']['bt_scratch_allocated'])} "
                f"launches={int(r['launches'])}",
                flush=True,
            )
    return recs


def run_formal_70():
    out_dir = OUT_ROOT / "formal-70"
    raw_dir = out_dir / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "formal_5plus70.json"
    recs = []

    # Part 1: Fixed Ring=1 Complete J0-J8 Ablation + Prod vs Profile (RTX: all; Intel: core + valid candidates)
    rtx_formal_suite = [
        # Fixed Ring=1, Profile=1
        ("J0_V20_Ring1_Prof1", ENV_J0_V20, True, True),
        ("J1_AI1Only_Ring1_Prof1", ENV_J1_AI1_ONLY, True, True),
        ("J2_AI2Only_Ring1_Prof1", ENV_J2_AI2_ONLY, True, True),
        ("J3_Joint_CoopWTA4_FUSE0_Ring1_Prof1", ENV_J3_COOP_WTA, True, True),
        ("J4_Joint_FullFuse_FUSE1_Ring1_Prof1", ENV_J4_FUSE1, True, True),
        ("J5_Joint_GrpSlim_FUSE2_Ring1_Prof1", ENV_J5_FUSE2, True, True),
        ("J6_Joint_HybridA3_FUSE3_Ring1_Prof1", ENV_J6_FUSE3, True, True),
        ("J7_Joint_OmitScratch_FUSE1_Ring1_Prof1", ENV_J7_OMIT_SCRATCH, True, True),
        ("J_Sub16Safe_OmitScratch_Ring1_Prof1", ENV_J_SUB16_SAFE, True, True),
        ("J_Sub8Mode4_OmitScratch_Ring1_Prof1", ENV_J_SUB8_MODE4, True, True),
        # Fixed Ring=1, Profile=0 (Production mode baseline vs candidates)
        ("J0_V20_Ring1_Prod", ENV_J0_V20, True, False),
        ("J8_Joint_OmitScratch_FUSE1_Ring1_Prod", ENV_J7_OMIT_SCRATCH, True, False),
        ("J5_Joint_GrpSlim_FUSE2_Ring1_Prod", ENV_J5_FUSE2, True, False),
        ("J_Sub8Mode4_OmitScratch_Ring1_Prod", ENV_J_SUB8_MODE4, True, False),
        # Part 2: Controlled Ring=0 vs Ring=1 study (V2.0, AI1-only, AI2-only, Integrated Prof1 & Prod)
        ("J0_V20_Ring0_Prof1", ENV_J0_V20, False, True),
        ("J1_AI1Only_Ring0_Prof1", ENV_J1_AI1_ONLY, False, True),
        ("J2_AI2Only_Ring0_Prof1", ENV_J2_AI2_ONLY, False, True),
        ("J7_Joint_OmitScratch_FUSE1_Ring0_Prof1", ENV_J7_OMIT_SCRATCH, False, True),
        ("J8_Joint_OmitScratch_FUSE1_Ring0_Prod", ENV_J7_OMIT_SCRATCH, False, False),
    ]

    intel_formal_suite = [
        # Fixed Ring=1, Profile=1 (Four core groups + WTA/backup variants)
        ("J0_V20_Ring1_Prof1", ENV_J0_V20, True, True),
        ("J1_AI1Only_Ring1_Prof1", ENV_J1_AI1_ONLY, True, True),
        ("J2_AI2Only_Ring1_Prof1", ENV_J2_AI2_ONLY, True, True),
        ("J3_Joint_CoopWTA4_FUSE0_Ring1_Prof1", ENV_J3_COOP_WTA, True, True),
        ("J4_Joint_FullFuse_FUSE1_Ring1_Prof1", ENV_J4_FUSE1, True, True),
        ("J5_Joint_GrpSlim_FUSE2_Ring1_Prof1", ENV_J5_FUSE2, True, True),
        ("J7_Joint_OmitScratch_FUSE1_Ring1_Prof1", ENV_J7_OMIT_SCRATCH, True, True),
        ("J_Sub8Mode4_OmitScratch_Ring1_Prof1", ENV_J_SUB8_MODE4, True, True),
        # Fixed Ring=1, Profile=0 Prod
        ("J0_V20_Ring1_Prod", ENV_J0_V20, True, False),
        ("J8_Joint_OmitScratch_FUSE1_Ring1_Prod", ENV_J7_OMIT_SCRATCH, True, False),
        # Controlled Ring=0 on Intel (V2.0, AI1-only, AI2-only, Integrated)
        ("J0_V20_Ring0_Prof1", ENV_J0_V20, False, True),
        ("J1_AI1Only_Ring0_Prof1", ENV_J1_AI1_ONLY, False, True),
        ("J2_AI2Only_Ring0_Prof1", ENV_J2_AI2_ONLY, False, True),
        ("J7_Joint_OmitScratch_FUSE1_Ring0_Prof1", ENV_J7_OMIT_SCRATCH, False, True),
        ("J8_Joint_OmitScratch_FUSE1_Ring0_Prod", ENV_J7_OMIT_SCRATCH, False, False),
    ]

    for dev, suite in (("RTX", rtx_formal_suite), ("Intel", intel_formal_suite)):
        for label, env, ring, prof in suite:
            print(f"[Formal 5+70] {dev} {label} (Ring={int(ring)}, Prof={int(prof)}) ...", flush=True)
            r = run_gpu_benchmark(
                device=dev,
                label=label,
                opt_env=env,
                tile=32,
                ring=ring,
                wg=16,
                frames=70,
                warmup=5,
                profile_on=prof,
                timeline_trace=prof,
                keep_kernels=False,
                save_raw_dir=raw_dir,
            )
            recs.append(r)
            out_json.write_text(json.dumps(recs, indent=2))
            print(
                f"  -> proc={r['processing_ms']['mean']:.3f}ms (p95={r['processing_ms']['p95']:.3f}) "
                f"cpu={r['cpu_ms']['mean']:.3f}ms cost={fmt(r['cost_total_ms'])} "
                f"sgm+wta={fmt(r['sgm_plus_wta_ms'])} spk={r['speckle_mean_ms']:.3f}ms "
                f"mib={r['device_mib']:.3f} launches={int(r['launches'])}",
                flush=True,
            )
    return recs


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "screen"):
        run_screen_20()
    if mode in ("all", "formal"):
        run_formal_70()
