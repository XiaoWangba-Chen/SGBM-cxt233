#!/usr/bin/env python3
"""V2.2 Comprehensive Correctness Verification Suite (All GPU runs locked via /tmp/sgbm-local-benchmark.lock)."""
import json
import os
import shutil
from pathlib import Path
import time
from v22_common import (
    BUILD_FAST,
    BUILD_GPU,
    CAND_A_V21,
    CAND_B_V21,
    CAND_C_V21,
    DATA_DIR,
    OUT_ROOT,
    extract_kernel_info,
    run_locked_cmd,
)

CORR_DIR = OUT_ROOT / "correctness"
GOLDEN_DIR = CORR_DIR / "golden-q4-hover35"


def clean_base_env():
    return {k: v for k, v in os.environ.items() if not k.startswith("SGBM_") and not k.startswith("AI1_")}


def run_unit_binaries():
    results = []
    for dev in ["RTX", "Intel"]:
        for bin_name in ["feature_correctness", "wta_correctness", "opencl_correctness"]:
            env = {**clean_base_env(), "SGBM_CL_DEVICE": dev}
            args = [str(BUILD_GPU / bin_name)]
            if bin_name == "opencl_correctness":
                args.append(str(DATA_DIR))
            p, wall_s, _, stray = run_locked_cmd(args, env, timeout=300)
            if p.returncode != 0:
                raise RuntimeError(f"{bin_name} FAILED on {dev}:\n{p.stdout[-500:]}\n{p.stderr[-500:]}")
            print(f"[Unit PASS] {dev:5s} {bin_name:22s} ({wall_s:.2f}s)", flush=True)
            results.append({"device": dev, "binary": bin_name, "pass": True, "sec": wall_s, "stray": stray})
    return results


def run_synthetic_44_matrix():
    cand_a = {**CAND_A_V21, "SGBM_SGM_COALESCED_SUB8": 1, "SGBM_SGM_HOST_OPT": 1}
    cand_b = {**CAND_B_V21, "SGBM_SGM_HOST_OPT": 1}
    cand_c = {**CAND_C_V21, "SGBM_SGM_COALESCED_SUB8": 1, "SGBM_SGM_HOST_OPT": 1}

    configs = [
        ("A0-CandA-Coal", {**cand_a, "SGBM_SGM_FUSE_WTA": 0}),
        ("A0-CandB", {**cand_b, "SGBM_SGM_FUSE_WTA": 0}),
        ("A0-CandC-Coal", {**cand_c, "SGBM_SGM_FUSE_WTA": 0}),
        ("A1-CandA-FullFuse-Host0", {**CAND_A_V21, "SGBM_SGM_COALESCED_SUB8": 1, "SGBM_SGM_FUSE_WTA": 1, "SGBM_SGM_HOST_OPT": 0}),
        ("A1-CandA-FullFuse-Host1", {**cand_a, "SGBM_SGM_FUSE_WTA": 1}),
        ("A1-CandB-FullFuse-Sub16", {**cand_b, "SGBM_SGM_FUSE_WTA": 1}),
        ("A1-CandC-FullFuse-Bidir", {**cand_c, "SGBM_SGM_FUSE_WTA": 1}),
        ("A1-CandC-Prefetch2", {**cand_c, "SGBM_SGM_PREFETCH_C": 2, "SGBM_SGM_FUSE_WTA": 1}),
        ("A2-CandA-GrpSlim8", {**cand_a, "SGBM_SGM_FUSE_WTA": 2}),
        ("A2-CandB-GrpSlim16", {**cand_b, "SGBM_SGM_FUSE_WTA": 2}),
        ("A2-CandC-GrpSlim8", {**cand_c, "SGBM_SGM_FUSE_WTA": 2}),
        ("A3-CandA-HybridDefault", {**cand_a, "SGBM_SGM_FUSE_WTA": 3, "SGBM_FUSE_MIN_WGS_PER_CU": 6}),
        ("A3-CandB-HybridSub16", {**cand_b, "SGBM_SGM_FUSE_WTA": 3, "SGBM_FUSE_MIN_WGS_PER_CU": 6}),
        ("A3-CandC-HybridStepDown", {**cand_c, "SGBM_SGM_FUSE_WTA": 3, "SGBM_FUSE_MIN_WGS_PER_CU": 32}),
    ]
    results = []
    kernel_caps = {}
    for dev in ["RTX", "Intel"]:
        for idx, (label, cfg) in enumerate(configs):
            for stream_tile in [0, 3, 5]:
                env = {**clean_base_env(), "SGBM_CL_DEVICE": dev, **{k: str(v) for k, v in cfg.items()}}
                if stream_tile > 0:
                    env["SGBM_CORRECTNESS_STREAMING"] = "1"
                    env["SGBM_STREAM_TILE"] = str(stream_tile)
                bin_path = BUILD_GPU / "sgm_correctness" if (idx == 0 and stream_tile == 0) else BUILD_FAST / "sgm_correctness"
                p, wall_s, _, stray = run_locked_cmd([str(bin_path)], env, timeout=300)
                if p.returncode != 0 or "PASS synthetic cases=44" not in p.stdout:
                    raise RuntimeError(
                        f"Synthetic 44 FAILED {dev} {label} tile={stream_tile}:\n{p.stdout[-600:]}\n{p.stderr[-600:]}"
                    )
                if idx == 0 and stream_tile == 0:
                    kernel_caps[dev] = extract_kernel_info(p.stderr)
                mode_tag = f"streamT{stream_tile}" if stream_tile > 0 else "nonstream"
                print(f"[Synth44 PASS] {dev:5s} {label:26s} {mode_tag:9s} ({wall_s:.2f}s)", flush=True)
                results.append({
                    "device": dev,
                    "label": label,
                    "mode": mode_tag,
                    "cases": 44,
                    "mismatches": 0,
                    "sec": wall_s,
                    "stray": stray,
                })
    return results, kernel_caps


def ensure_golden():
    if GOLDEN_DIR.exists() and len(list(GOLDEN_DIR.glob("frame*-depth.bin"))) == 35:
        print("[Golden] Verified existing 35-pair AVX2 Q4+LR+Depth golden.", flush=True)
        return
    if GOLDEN_DIR.exists():
        shutil.rmtree(GOLDEN_DIR)
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    env = {**clean_base_env(), "SGBM_Q4_DIR": str(GOLDEN_DIR), "OPENBLAS_NUM_THREADS": "1"}
    cmd = [str(BUILD_GPU / "custom_benchmark"), str(DATA_DIR), "4", "1", "0", "35", "128", "avx2", "3", "2"]
    t0 = time.monotonic()
    p, wall_s, _, _ = run_locked_cmd(cmd, env, timeout=300)
    if p.returncode != 0:
        raise RuntimeError(f"AVX2 Golden generation failed:\n{p.stderr[-600:]}")
    print(f"[Golden] Generated 35-pair AVX2 Q4+LR+Depth golden in {wall_s:.2f}s", flush=True)


def run_hover35_q4_golden():
    ensure_golden()
    cand_a = {**CAND_A_V21, "SGBM_SGM_COALESCED_SUB8": 1, "SGBM_SGM_HOST_OPT": 1}
    cand_b = {**CAND_B_V21, "SGBM_SGM_HOST_OPT": 1}
    cand_c = {**CAND_C_V21, "SGBM_SGM_COALESCED_SUB8": 1, "SGBM_SGM_HOST_OPT": 1}

    suite = [
        ("A0-CandC-T32", 32, {**cand_c, "SGBM_SGM_FUSE_WTA": 0}),
        ("A1-CandA-Sub8-T32", 32, {**cand_a, "SGBM_SGM_FUSE_WTA": 1}),
        ("A1-CandA-Sub8-T64", 64, {**cand_a, "SGBM_SGM_FUSE_WTA": 1}),
        ("A1-CandB-Sub16-T32", 32, {**cand_b, "SGBM_SGM_FUSE_WTA": 1}),
        ("A1-CandB-Sub16-T64", 64, {**cand_b, "SGBM_SGM_FUSE_WTA": 1}),
        ("A1-CandC-Bidir-T32", 32, {**cand_c, "SGBM_SGM_FUSE_WTA": 1}),
        ("A1-CandC-Bidir-T64", 64, {**cand_c, "SGBM_SGM_FUSE_WTA": 1}),
        ("A2-CandA-GrpSlim8-T32", 32, {**cand_a, "SGBM_SGM_FUSE_WTA": 2}),
        ("A2-CandB-GrpSlim16-T32", 32, {**cand_b, "SGBM_SGM_FUSE_WTA": 2}),
        ("A2-CandC-GrpSlim8-T32", 32, {**cand_c, "SGBM_SGM_FUSE_WTA": 2}),
        ("A3-CandC-Hybrid-T32", 32, {**cand_c, "SGBM_SGM_FUSE_WTA": 3}),
        ("A3-CandC-Hybrid-T64", 64, {**cand_c, "SGBM_SGM_FUSE_WTA": 3}),
    ]
    results = []
    for dev in ["RTX", "Intel"]:
        for name, tile, cfg in suite:
            env = {
                **clean_base_env(),
                "SGBM_CL_DEVICE": dev,
                "SGBM_Q4_DIR": str(GOLDEN_DIR),
                "SGBM_STREAM_TILE": str(tile),
                "SGBM_CL_WG": "16",
                "SGBM_CL_LAYOUT": "4",
                "SGBM_STREAM_RING": "0",
                "OPENBLAS_NUM_THREADS": "1",
                **{k: str(v) for k, v in cfg.items()},
            }
            cmd = [str(BUILD_GPU / "custom_benchmark"), str(DATA_DIR), "4", "1", "0", "35", "128", "gpu_stream", "3", "0"]
            p, wall_s, _, stray = run_locked_cmd(cmd, env, timeout=600)
            if p.returncode != 0:
                raise RuntimeError(f"Q4 Golden FAILED {dev} {name} (rc={p.returncode}):\n{p.stderr[-600:]}")
            print(f"[Q4Golden PASS] {dev:5s} {name:24s} T={tile:2d} 35/35 pairs exact ({wall_s:.2f}s)", flush=True)
            results.append({"device": dev, "name": name, "tile": tile, "pairs": 35, "mismatches": 0, "sec": wall_s, "stray": stray})
    return results


def run_hover35_full_intermediate():
    cand_c = {**CAND_C_V21, "SGBM_SGM_COALESCED_SUB8": 1, "SGBM_SGM_HOST_OPT": 1}
    checks = [
        ("RTX", "A1-CandC-FullFuse-T32", {**cand_c, "SGBM_SGM_FUSE_WTA": 1}),
        ("RTX", "A2-CandC-GrpSlim8-T32", {**cand_c, "SGBM_SGM_FUSE_WTA": 2}),
        ("RTX", "A3-CandC-Hybrid-T32", {**cand_c, "SGBM_SGM_FUSE_WTA": 3}),
        ("Intel", "A1-CandC-FullFuse-T32", {**cand_c, "SGBM_SGM_FUSE_WTA": 1}),
        ("Intel", "A2-CandC-GrpSlim8-T32", {**cand_c, "SGBM_SGM_FUSE_WTA": 2}),
    ]
    results = []
    for dev, name, cfg in checks:
        env = {
            **clean_base_env(),
            "SGBM_CL_DEVICE": dev,
            "SGBM_CORRECTNESS_STREAMING": "1",
            "SGBM_STREAM_TILE": "32",
            **{k: str(v) for k, v in cfg.items()},
        }
        p, wall_s, _, stray = run_locked_cmd([str(BUILD_FAST / "sgm_correctness"), str(DATA_DIR)], env, timeout=900)
        if p.returncode != 0 or "PASS hover35 both sides" not in p.stdout:
            raise RuntimeError(f"Full hover35 intermediate FAILED {dev} {name}:\n{p.stdout[-600:]}\n{p.stderr[-600:]}")
        line = [x for x in p.stdout.splitlines() if "PASS hover35 both sides" in x][-1]
        print(f"[FullInterm PASS] {dev:5s} {name:24s} | {line} ({wall_s:.2f}s)", flush=True)
        results.append({"device": dev, "name": name, "summary": line, "sec": wall_s, "stray": stray})
    return results


def main():
    CORR_DIR.mkdir(parents=True, exist_ok=True)
    unit = run_unit_binaries()
    synth, kernel_caps = run_synthetic_44_matrix()
    q4 = run_hover35_q4_golden()
    interm = run_hover35_full_intermediate()
    summary = {
        "unit_binaries": unit,
        "synthetic_44": synth,
        "hover35_q4_golden": q4,
        "hover35_full_intermediate": interm,
        "kernel_resources": kernel_caps,
    }
    (CORR_DIR / "v22_correctness_summary.json").write_text(json.dumps(summary, indent=2))
    print("ALL V2.2 CORRECTNESS SUITES PASSED WITH 0 MISMATCHES!", flush=True)


if __name__ == "__main__":
    main()
