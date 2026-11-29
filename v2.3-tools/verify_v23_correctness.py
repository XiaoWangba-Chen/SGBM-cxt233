#!/usr/bin/env python3
"""Comprehensive V2.3 Joint Correctness & Buffer Lifetime Verification Suite."""
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v23_common import (
    BUILD_GPU,
    DATA_DIR,
    ENV_J1_AI1_ONLY,
    ENV_J3_COOP_WTA,
    ENV_J4_FUSE1,
    ENV_J5_FUSE2,
    ENV_J6_FUSE3,
    ENV_J_SUB8_MODE4,
    ENV_J_SUB16_SAFE,
    OUT_ROOT,
    clean_base_env,
    run_locked_cmd,
)

CORR_DIR = OUT_ROOT / "correctness"
GOLDEN_DIR = CORR_DIR / "depth-golden-scalar"


def run_step(name, cmd, extra_env=None, timeout=2400):
    env = {**clean_base_env(), "OPENBLAS_NUM_THREADS": "1"}
    if extra_env:
        for k, v in extra_env.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = str(v)
    print(f"[RUN] {name} ...", flush=True)
    p, wall_s, lock_wait_s, stray, tel = run_locked_cmd(cmd, env, timeout=timeout)
    log_path = CORR_DIR / "logs" / f"{name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(f"=== CMD: {' '.join(cmd)} ===\n=== STDOUT ===\n{p.stdout}\n=== STDERR ===\n{p.stderr}\n")
    if p.returncode != 0:
        print(f"[FAIL] {name} rc={p.returncode}\n{p.stderr[-800:]}\n{p.stdout[-800:]}", flush=True)
        raise RuntimeError(f"Correctness failure in {name}")
    tail = (p.stdout.strip().splitlines() or ["OK"])[-1]
    print(f"[PASS] {name} ({wall_s:.2f}s) -> {tail}", flush=True)
    return {
        "name": name,
        "rc": p.returncode,
        "wall_s": round(wall_s, 3),
        "lock_wait_s": round(lock_wait_s, 4),
        "foreign_gpu_procs": stray,
        "summary_line": tail,
    }


def main():
    CORR_DIR.mkdir(parents=True, exist_ok=True)
    results = {"steps": []}

    # 1. CTest
    results["steps"].append(
        run_step("01_ctest_cpu_reference", ["ctest", "--test-dir", str(BUILD_GPU), "--output-on-failure"])
    )

    # 2. Feature / WTA / Cost synthetic checks + 16-step multi-frame buffer switch test on RTX & Intel
    for dev in ("RTX", "Intel"):
        results["steps"].append(
            run_step(f"02_{dev}_feature_correctness", [str(BUILD_GPU / "feature_correctness")], {"SGBM_CL_DEVICE": dev})
        )
        results["steps"].append(
            run_step(f"02_{dev}_wta_correctness", [str(BUILD_GPU / "wta_correctness")], {"SGBM_CL_DEVICE": dev})
        )
        results["steps"].append(
            run_step(
                f"02_{dev}_opencl_cost_synthetic",
                [str(BUILD_GPU / "opencl_correctness"), "--synthetic-only"],
                {"SGBM_CL_DEVICE": dev, "AI1_BT_VEC4": 1, "AI1_BLOCK_VEC4": 1},
            )
        )
        results["steps"].append(
            run_step(
                f"03_{dev}_v23_buffer_switch_hover35",
                [str(BUILD_GPU / "v23_buffer_switch_test"), str(DATA_DIR)],
                {"SGBM_CL_DEVICE": dev},
            )
        )

    # 3. 44-case synthetic boundary suite (D128 int16/int32, non-D128, narrow/odd-even N, Ring 0/1, tail tiles T=3, Prof 0/1, HostOpt 0/1, A3 fallback)
    env_j7 = {**ENV_J4_FUSE1, "SGBM_OMIT_BT_SCRATCH": 1}
    synth_matrix = [
        ("J1_AI1Only_Ring1", ENV_J1_AI1_ONLY, 1, 1),
        ("J3_CoopWTA4_FUSE0_Ring1", ENV_J3_COOP_WTA, 1, 1),
        ("J4_FullFuse_FUSE1_Ring1", ENV_J4_FUSE1, 1, 1),
        ("J5_GrpSlim_FUSE2_Ring1", ENV_J5_FUSE2, 1, 1),
        ("J6_HybridA3_FUSE3_Ring1", ENV_J6_FUSE3, 1, 1),
        ("J6_HybridA3_ForcedA2Fallback_Ring1", {**ENV_J6_FUSE3, "SGBM_FUSE_MIN_WGS_PER_CU": 32, "SGBM_OMIT_BT_SCRATCH": 1}, 1, 1),
        ("J7_OmitScratch_FUSE1_Ring1", env_j7, 1, 1),
        ("J7_OmitScratch_FUSE1_Ring0", env_j7, 0, 1),
        ("J7_OmitScratch_HostOpt0_Ring1", {**env_j7, "SGBM_SGM_HOST_OPT": 0}, 1, 1),
        ("J8_ProdFastQueue_Prof0_Ring1", env_j7, 1, 0),
        ("Sub16Safe_OmitScratch_Ring1", ENV_J_SUB16_SAFE, 1, 1),
        ("Sub8Mode4_OmitScratch_Ring1", ENV_J_SUB8_MODE4, 1, 1),
    ]

    for dev in ("RTX", "Intel"):
        for tag, cfg_env, ring, prof in synth_matrix:
            e = {
                **cfg_env,
                "SGBM_CL_DEVICE": dev,
                "SGBM_CORRECTNESS_STREAMING": 1,
                "SGBM_STREAM_TILE": 3,  # Forces multi-tile + tail-tile boundaries across H=5, 9, 13!
                "SGBM_STREAM_RING": ring,
                "SGBM_CL_WG": 16,
                "SGBM_CL_LAYOUT": 4,
                "SGBM_PROFILE": prof,
            }
            results["steps"].append(
                run_step(f"04_{dev}_synth44_{tag}", [str(BUILD_GPU / "sgm_correctness")], e)
            )

    # 4. Generate / verify 140-file CPU scalar golden on hover35 (70 Q4 png + 35 LR png + 35 Depth bin = 140 files)
    if GOLDEN_DIR.exists():
        shutil.rmtree(GOLDEN_DIR)
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    results["steps"].append(
        run_step(
            "05_generate_cpu_scalar_140_golden",
            [str(BUILD_GPU / "custom_benchmark"), str(DATA_DIR), "4", "1", "0", "35", "128", "scalar", "3", "0"],
            {"SGBM_Q4_DIR": str(GOLDEN_DIR)},
        )
    )
    golden_files = list(GOLDEN_DIR.iterdir())
    if len(golden_files) != 140:
        raise RuntimeError(f"Expected 140 golden files in {GOLDEN_DIR}, found {len(golden_files)}")
    results["golden_140_count"] = len(golden_files)

    # Also cross-check against AI1_V22/depth-golden if present!
    ai1_golden = Path("/home/cxt/SB/zjl_uav/sgbm-benchmark-v2.2-cost-memory/AI1_V22/depth-golden")
    if ai1_golden.exists():
        diff_cnt = 0
        for gf in golden_files:
            af = ai1_golden / gf.name
            if not af.exists() or gf.read_bytes() != af.read_bytes():
                diff_cnt += 1
        results["cross_check_ai1_v22_golden_diffs"] = diff_cnt
        if diff_cnt != 0:
            raise RuntimeError(f"Golden mismatch vs AI1_V22/depth-golden: {diff_cnt}")

    # Verify 140 files across GPU joint candidates on RTX and Intel
    q4_candidates_rtx = [
        ("J1_AI1Only_T32_Ring1", ENV_J1_AI1_ONLY, 32, 1, 1),
        ("J3_CoopWTA4_FUSE0_T32_Ring1", ENV_J3_COOP_WTA, 32, 1, 1),
        ("J4_FullFuse_FUSE1_T32_Ring1", ENV_J4_FUSE1, 32, 1, 1),
        ("J5_GrpSlim_FUSE2_T32_Ring1", ENV_J5_FUSE2, 32, 1, 1),
        ("J6_HybridA3_FUSE3_T32_Ring1", ENV_J6_FUSE3, 32, 1, 1),
        ("J7_OmitScratch_FUSE1_T32_Ring1", env_j7, 32, 1, 1),
        ("J7_OmitScratch_FUSE1_T32_Ring0", env_j7, 32, 0, 1),
        ("J8_ProdFastQueue_T32_Ring1_Prof0", env_j7, 32, 1, 0),
        ("J7_OmitScratch_T16_Ring1", env_j7, 16, 1, 1),
        ("J7_OmitScratch_T64_Ring1", env_j7, 64, 1, 1),
        ("Sub16Safe_OmitScratch_T32_Ring1", ENV_J_SUB16_SAFE, 32, 1, 1),
        ("Sub8Mode4_OmitScratch_T32_Ring1", ENV_J_SUB8_MODE4, 32, 1, 1),
    ]
    for tag, cfg_env, tile, ring, prof in q4_candidates_rtx:
        results["steps"].append(
            run_step(
                f"06_RTX_hover35_140files_{tag}",
                [str(BUILD_GPU / "custom_benchmark"), str(DATA_DIR), "4", "1", "0", "35", "128", "gpu_stream", "3", "0"],
                {
                    **cfg_env,
                    "SGBM_CL_DEVICE": "RTX",
                    "SGBM_STREAM_TILE": tile,
                    "SGBM_STREAM_RING": ring,
                    "SGBM_CL_WG": 16,
                    "SGBM_CL_LAYOUT": 4,
                    "SGBM_PROFILE": prof,
                    "SGBM_Q4_DIR": str(GOLDEN_DIR),
                },
            )
        )

    q4_candidates_intel = [
        ("J3_CoopWTA4_FUSE0_T32_Ring1", ENV_J3_COOP_WTA, 32, 1, 1),
        ("J5_GrpSlim_FUSE2_T32_Ring1", ENV_J5_FUSE2, 32, 1, 1),
        ("J7_OmitScratch_FUSE1_T32_Ring1", env_j7, 32, 1, 1),
        ("J8_ProdFastQueue_T32_Ring1_Prof0", env_j7, 32, 1, 0),
        ("Sub8Mode4_OmitScratch_T32_Ring1", ENV_J_SUB8_MODE4, 32, 1, 1),
    ]
    for tag, cfg_env, tile, ring, prof in q4_candidates_intel:
        results["steps"].append(
            run_step(
                f"06_Intel_hover35_140files_{tag}",
                [str(BUILD_GPU / "custom_benchmark"), str(DATA_DIR), "4", "1", "0", "35", "128", "gpu_stream", "3", "0"],
                {
                    **cfg_env,
                    "SGBM_CL_DEVICE": "Intel",
                    "SGBM_STREAM_TILE": tile,
                    "SGBM_STREAM_RING": ring,
                    "SGBM_CL_WG": 16,
                    "SGBM_CL_LAYOUT": 4,
                    "SGBM_PROFILE": prof,
                    "SGBM_Q4_DIR": str(GOLDEN_DIR),
                },
            )
        )

    # 5. Full 35-pair hover35 all-intermediate verification (37.6B elements) on final candidate J7!
    results["steps"].append(
        run_step(
            "07_RTX_hover35_full_intermediates_J7_OmitScratch_Ring1",
            [str(BUILD_GPU / "sgm_correctness"), str(DATA_DIR)],
            {
                **env_j7,
                "SGBM_CL_DEVICE": "RTX",
                "SGBM_CORRECTNESS_STREAMING": 1,
                "SGBM_STREAM_TILE": 32,
                "SGBM_STREAM_RING": 1,
                "SGBM_CL_WG": 16,
                "SGBM_CL_LAYOUT": 4,
                "SGBM_PROFILE": 1,
            },
            timeout=2400,
        )
    )

    out_json = CORR_DIR / "correctness_v23.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nALL V2.3 CORRECTNESS CHECKS PASSED ({len(results['steps'])} suites)! Saved to {out_json}", flush=True)


if __name__ == "__main__":
    main()
