#!/usr/bin/env python3
"""V2.3 Phase C (Tile T16/T32/T64 Screening), Phase D (50+525 A/B/A/B Long Retest), and Phase E (OpenCV & Custom CPU Comparison)."""
import csv
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v23_common import (
    BUILD_CPU,
    BUILD_GPU,
    DATA_DIR,
    ENV_J0_V20,
    ENV_J4_FUSE1,
    ENV_J5_FUSE2,
    ENV_J_SUB8_MODE4,
    OUT_ROOT,
    clean_base_env,
    run_gpu_benchmark,
    run_locked_cmd,
    stat_dict,
)

ENV_J7_OMIT_SCRATCH = {**ENV_J4_FUSE1, "SGBM_OMIT_BT_SCRATCH": 1}
BUILD_CPU_OPT = OUT_ROOT.parent / "host-cpu-opt"


def fmt(v):
    return f"{v:.3f}" if v is not None else "null"


def run_tile_screening():
    out_dir = OUT_ROOT / "tile-screening"
    raw_dir = out_dir / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "tile_t16_t32_t64_formal70.json"
    recs = []

    # Test ONLY T16, T32, T64 on valid joint candidates (Ring=1, both Profile=1 and Profile=0 Prod)
    for dev in ("RTX", "Intel"):
        for cand_name, cand_env in (
            ("J7_FullFuse_OmitScratch", ENV_J7_OMIT_SCRATCH),
            ("J5_GrpSlim_FUSE2", ENV_J5_FUSE2),
            ("J_Sub8Mode4_OmitScratch", ENV_J_SUB8_MODE4),
        ):
            # On Intel run J7 across T16/T32/T64 (Prof1 + Prod) and J5 at T16/T32/T64 (Prof1)
            if dev == "Intel" and cand_name == "J_Sub8Mode4_OmitScratch":
                continue
            for tile in (16, 32, 64):
                for prof in (True, False):
                    if cand_name != "J7_FullFuse_OmitScratch" and not prof:
                        continue
                    label = f"Tile_{cand_name}_T{tile}_Ring1_{'Prof1' if prof else 'Prod'}"
                    print(f"[Tile 5+70] {dev} {label} ...", flush=True)
                    r = run_gpu_benchmark(
                        device=dev,
                        label=label,
                        opt_env=cand_env,
                        tile=tile,
                        ring=True,
                        wg=16,
                        frames=70,
                        warmup=5,
                        profile_on=prof,
                        timeline_trace=prof,
                        save_raw_dir=raw_dir,
                    )
                    recs.append(r)
                    out_json.write_text(json.dumps(recs, indent=2))
                    print(
                        f"  -> T={tile} proc={r['processing_ms']['mean']:.3f}ms (p95={r['processing_ms']['p95']:.3f}) "
                        f"cpu={r['cpu_ms']['mean']:.3f}ms mib={r['device_mib']:.3f} launches={int(r['launches'])}",
                        flush=True,
                    )
    return recs


def run_final_525_abab():
    out_dir = OUT_ROOT / "final-525-abab"
    raw_dir = out_dir / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "final_50plus525_abab.json"
    recs = []

    # 1. RTX 4060 Interleaved A/B/A/B (50 warmup + 525 frames) in Profile=1 AND Profile=0 Prod + J5 & T64
    rtx_525_plan = [
        # Profile=1 A/B/A/B: V2.0 Baseline (A) vs V2.3 Integrated J7 (B)
        ("RTX_ABAB1_A_V20_T32_Ring1_Prof1", ENV_J0_V20, 32, True, True),
        ("RTX_ABAB1_B_V23_J7_T32_Ring1_Prof1", ENV_J7_OMIT_SCRATCH, 32, True, True),
        ("RTX_ABAB2_A_V20_T32_Ring1_Prof1", ENV_J0_V20, 32, True, True),
        ("RTX_ABAB2_B_V23_J7_T32_Ring1_Prof1", ENV_J7_OMIT_SCRATCH, 32, True, True),
        # Production Mode (Profile=0) A/B/A/B: V2.0 Prod (A) vs V2.3 J8 Prod (B)
        ("RTX_Prod_ABAB1_A_V20_T32_Ring1_Prod", ENV_J0_V20, 32, True, False),
        ("RTX_Prod_ABAB1_B_V23_J8_T32_Ring1_Prod", ENV_J7_OMIT_SCRATCH, 32, True, False),
        ("RTX_Prod_ABAB2_A_V20_T32_Ring1_Prod", ENV_J0_V20, 32, True, False),
        ("RTX_Prod_ABAB2_B_V23_J8_T32_Ring1_Prod", ENV_J7_OMIT_SCRATCH, 32, True, False),
        # Secondary candidates on RTX 50+525: J5 (A2), T16 Low-Mem, T64 High-Throughput
        ("RTX_Final525_V23_J5_FUSE2_T32_Ring1_Prof1", ENV_J5_FUSE2, 32, True, True),
        ("RTX_Final525_V23_J7_T16_Ring1_Prof1", ENV_J7_OMIT_SCRATCH, 16, True, True),
        ("RTX_Final525_V23_J7_T64_Ring1_Prof1", ENV_J7_OMIT_SCRATCH, 64, True, True),
        ("RTX_Final525_V23_J8_T64_Ring1_Prod", ENV_J7_OMIT_SCRATCH, 64, True, False),
    ]

    for label, env, tile, ring, prof in rtx_525_plan:
        print(f"[Final 50+525] RTX {label} ...", flush=True)
        r = run_gpu_benchmark(
            device="RTX",
            label=label,
            opt_env=env,
            tile=tile,
            ring=ring,
            wg=16,
            frames=525,
            warmup=50,
            profile_on=prof,
            timeline_trace=prof,
            save_raw_dir=raw_dir,
        )
        recs.append(r)
        out_json.write_text(json.dumps(recs, indent=2))
        print(
            f"  -> proc={r['processing_ms']['mean']:.3f}ms (p50={r['processing_ms']['p50']:.3f}, "
            f"p95={r['processing_ms']['p95']:.3f}, p99={r['processing_ms']['p99']:.3f}) "
            f"cpu={r['cpu_ms']['mean']:.3f}ms mib={r['device_mib']:.3f}",
            flush=True,
        )

    # 2. Intel UHD Unified Memory 50+525 Long-Sequence Retest (V2.0 Baseline + J7 + J5 + J8-Prod)
    intel_525_plan = [
        ("Intel_Final525_V20_T32_Ring1_Prof1", ENV_J0_V20, 32, True, True),
        ("Intel_Final525_V23_J7_T32_Ring1_Prof1", ENV_J7_OMIT_SCRATCH, 32, True, True),
        ("Intel_Final525_V23_J5_FUSE2_T32_Ring1_Prof1", ENV_J5_FUSE2, 32, True, True),
        ("Intel_Final525_V23_J8_T32_Ring1_Prod", ENV_J7_OMIT_SCRATCH, 32, True, False),
    ]

    for label, env, tile, ring, prof in intel_525_plan:
        print(f"[Final 50+525] Intel {label} ...", flush=True)
        r = run_gpu_benchmark(
            device="Intel",
            label=label,
            opt_env=env,
            tile=tile,
            ring=ring,
            wg=16,
            frames=525,
            warmup=50,
            profile_on=prof,
            timeline_trace=prof,
            save_raw_dir=raw_dir,
        )
        recs.append(r)
        out_json.write_text(json.dumps(recs, indent=2))
        print(
            f"  -> proc={r['processing_ms']['mean']:.3f}ms (p50={r['processing_ms']['p50']:.3f}, "
            f"p95={r['processing_ms']['p95']:.3f}, p99={r['processing_ms']['p99']:.3f}) "
            f"cpu={r['cpu_ms']['mean']:.3f}ms mib={r['device_mib']:.3f}",
            flush=True,
        )
    return recs


def run_cpu_or_opencv_bench(binary: Path, label: str, backend: str, threads: int, parallel_mode: int, profile_on: bool, frames=70, warmup=5, save_raw_dir: Path = None):
    env = {
        **clean_base_env(),
        "OPENBLAS_NUM_THREADS": "1",
        "SGBM_PROFILE": "1" if profile_on else "0",
    }
    cmd = [
        str(binary),
        str(DATA_DIR),
        str(threads),
        "1",
        str(warmup),
        str(frames),
        "128",
        backend,
        "3",
        str(parallel_mode),
    ]
    p, wall_s, lock_wait_s, stray, telemetry = run_locked_cmd(cmd, env, timeout=2400)
    if save_raw_dir is not None:
        save_raw_dir.mkdir(parents=True, exist_ok=True)
        (save_raw_dir / f"CPU-{label}.csv").write_text(p.stdout)
        (save_raw_dir / f"CPU-{label}.log").write_text(p.stderr)
    if p.returncode != 0:
        raise RuntimeError(f"CPU benchmark failed ({label}):\n{p.stderr[-800:]}")

    lines = p.stdout.splitlines()
    hdr = next(i for i, x in enumerate(lines) if x.startswith("frame,processing_ms,"))
    ncols = len(lines[hdr].split(","))
    rows = list(
        csv.DictReader(
            [lines[hdr]]
            + [x for x in lines[hdr + 1 :] if x.split(",")[0].isdigit() and len(x.split(",")) == ncols]
        )
    )
    col = lambda k: [float(r[k]) for r in rows]
    pair_col = lambda k: [float(r["left_" + k]) + float(r["right_" + k]) for r in rows]
    rss_m = re.search(r"peak_rss_kib=(\d+)", p.stderr)
    peak_rss_mib = int(rss_m.group(1)) / 1024.0 if rss_m else None

    is_opencv = backend == "opencv"
    rec = {
        "label": label,
        "backend": backend,
        "threads": threads,
        "parallel_mode": parallel_mode,
        "profile_on": profile_on,
        "frames": frames,
        "warmup": warmup,
        "wall_s": wall_s,
        "telemetry": telemetry,
        "processing_ms": stat_dict(col("processing_ms")),
        "cpu_ms": stat_dict(col("cpu_ms")),
        "submit_wait_ms": stat_dict(col("submit_wait_ms")),
        "remap_mean_ms": sum(col("remap_ms")) / len(rows),
        "left_mean_ms": sum(col("left_ms")) / len(rows),
        "right_mean_ms": sum(col("right_ms")) / len(rows),
        "pair_mean_ms": sum(col("pair_ms")) / len(rows),
        "lr_mean_ms": sum(col("lr_ms")) / len(rows),
        "depth_mean_ms": sum(col("depth_ms")) / len(rows),
        "post_mean_ms": sum(col("post_ms")) / len(rows),
        "cpu_stages_ms": None
        if is_opencv
        else {
            "prep_ms": sum(pair_col("prep_ms")) / len(rows) if profile_on else None,
            "bt_ms": sum(pair_col("bt_ms")) / len(rows) if profile_on else None,
            "window_ms": sum(pair_col("window_ms")) / len(rows) if profile_on else None,
            "convert_ms": sum(pair_col("convert_ms")) / len(rows) if profile_on else None,
            "aggregate_ms": sum(pair_col("aggregate_ms")) / len(rows) if profile_on else None,
            "select_ms": sum(pair_col("select_ms")) / len(rows) if profile_on else None,
            "speckle_ms": sum(pair_col("speckle_ms")) / len(rows),
        },
        "peak_rss_mib": peak_rss_mib,
        "sampled": int(rows[0]["sampled"]),
        "left_positive_mean": sum(col("left_positive")) / len(rows),
        "lr_candidates_mean": sum(col("lr_candidates")) / len(rows),
        "lr_rejected_mean": sum(col("lr_rejected")) / len(rows),
        "matched_mean": sum(col("matched")) / len(rows),
        "valid_mean": sum(col("valid")) / len(rows),
    }
    return rec


def run_opencv_and_cpu_comparison():
    out_dir = OUT_ROOT / "opencv-comparison"
    raw_dir = out_dir / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "opencv_cpu_comparison_5plus70.json"
    recs = []

    cpu_plan = [
        (BUILD_CPU / "custom_benchmark", "OpenCV_SGBM_3WAY_1T", "opencv", 1, 0, False),
        (BUILD_CPU / "custom_benchmark", "OpenCV_SGBM_3WAY_4T", "opencv", 4, 0, False),
        (BUILD_CPU / "custom_benchmark", "OpenCV_SGBM_3WAY_8T", "opencv", 8, 0, False),
        (BUILD_CPU / "custom_benchmark", "Custom_CPU_Scalar_Serial_Prof1", "scalar", 4, 0, True),
        (BUILD_CPU / "custom_benchmark", "Custom_CPU_Scalar_ParallelLR_Prod", "scalar", 4, 1, False),
        (BUILD_CPU / "custom_benchmark", "Custom_CPU_AVX2_Base_Serial_Prof1", "avx2", 4, 0, True),
        (BUILD_CPU / "custom_benchmark", "Custom_CPU_AVX2_Base_Serial_Prod", "avx2", 4, 0, False),
        (BUILD_CPU / "custom_benchmark", "Custom_CPU_AVX2_Base_ParallelLR_Prod", "avx2", 4, 1, False),
    ]
    if (BUILD_CPU_OPT / "custom_benchmark").exists():
        cpu_plan.extend(
            [
                (BUILD_CPU_OPT / "custom_benchmark", "Custom_CPU_AVX2_Stage4Opt_Serial_Prof1", "avx2", 4, 0, True),
                (BUILD_CPU_OPT / "custom_benchmark", "Custom_CPU_AVX2_Stage4Opt_Serial_Prod", "avx2", 4, 0, False),
                (BUILD_CPU_OPT / "custom_benchmark", "Custom_CPU_AVX2_Stage4Opt_ParallelLR_Prod", "avx2", 4, 1, False),
            ]
        )

    for binary, label, backend, threads, par_mode, prof in cpu_plan:
        print(f"[CPU/OpenCV 5+70] {label} ...", flush=True)
        r = run_cpu_or_opencv_bench(binary, label, backend, threads, par_mode, prof, frames=70, warmup=5, save_raw_dir=raw_dir)
        recs.append(r)
        out_json.write_text(json.dumps(recs, indent=2))
        spk = r["cpu_stages_ms"]["speckle_ms"] if r["cpu_stages_ms"] else None
        print(
            f"  -> proc={r['processing_ms']['mean']:.3f}ms (p95={r['processing_ms']['p95']:.3f}) "
            f"cpu={r['cpu_ms']['mean']:.3f}ms spk={fmt(spk)} matched={r['matched_mean']:.1f} valid={r['valid_mean']:.1f}",
            flush=True,
        )
    return recs


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "tile"):
        run_tile_screening()
    if mode in ("all", "opencv"):
        run_opencv_and_cpu_comparison()
    if mode in ("all", "final525"):
        run_final_525_abab()
