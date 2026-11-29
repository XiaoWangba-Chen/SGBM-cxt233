#!/usr/bin/env python3
"""V2.4 AI2 Campaign Orchestrator:
- Clean builds (V2.4 G, AI2 producer tools, isolated V2.3 3035646 reference)
- Standard GPU matrix + extra config verification + V2.3 cross-check
- Strict automated GPU_ACCEPTANCE.json certification (never manual)
- Gated screen (5+20) and continuous-lock paired ABBA (5+70, 50+525)
- OpenCV 3WAY 1/2/4T screening & paired ABBA comparison
- Independent steady_clock fixed-rate producer exploration & paired ABBA retests
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ai2_common as cm

V23_COMMIT = "3035646ed035f3601e59a4f30abcaf7a8f53329f"
UAV_NAV_CMAKE_DIR = "/home/cxt/SB/zjl_uav/.unav-local/sdk/lib/cmake/uav_nav"


def benchmark_argv(
    exe: Path,
    data_dir: Path,
    threads: int,
    warmup: int,
    frames: int,
    backend: str = "gpu_stream",
    disparities: int = 128,
    paths: int = 3,
    parallel: int = 0,
) -> list[str]:
    return [
        str(exe.resolve()),
        str(data_dir.resolve()),
        str(threads),
        "1",
        str(warmup),
        str(frames),
        str(disparities),
        backend,
        str(paths),
        str(parallel),
    ]


def assert_hover_active_config(
    folder: Path,
    device: str,
    variant: str,
    profile: int,
    tile: int,
    ring: int,
    preset: str,
    expect_v24_trace: bool = True,
) -> dict[str, Any]:
    """Verify actual executed configuration from stderr.log and stdout.csv rather than
    trusting environment variables alone.
    """
    meta = json.loads((folder / "metadata.json").read_text())
    obs = meta.get("active_config_observed", {})
    rows = cm.parse_benchmark_csv(folder)
    if not rows:
        raise RuntimeError(f"{folder.name}: empty CSV")

    sel_dev = obs.get("opencl_selected_device", "")
    if device == "RTX" and "RTX" not in sel_dev:
        raise RuntimeError(f"{folder.name}: expected RTX device, observed '{sel_dev}'")
    if device == "Intel" and "Intel" not in sel_dev:
        raise RuntimeError(f"{folder.name}: expected Intel device, observed '{sel_dev}'")

    # SgmKernel::OpenClSgmStreaming is enumerator index 10 (from config.custom_kernel == 7)
    if obs.get("actual_custom_kernel") != 10:
        raise RuntimeError(f"{folder.name}: actual_custom_kernel != 10 (OpenClSgmStreaming) ({obs})")

    opt_exp, ov_exp = cm.VARIANTS[variant]
    if expect_v24_trace:
        v24_cfg = obs.get("v24_active_config")
        if v24_cfg != {"overlap": ov_exp, "speckle_opt": opt_exp, "shared": 1}:
            raise RuntimeError(
                f"{folder.name}: v24_active_config mismatch: got {v24_cfg}, "
                f"expected overlap={ov_exp} speckle_opt={opt_exp} shared=1"
            )

    r0 = rows[0]
    ev_prof = int(float(r0["left_events_profiled"]))
    fast_q = int(float(r0["left_fast_queue_active"]))
    act_ring = int(float(r0["left_active_ring"]))
    act_fmode = int(float(r0["left_active_fmode"]))
    bts_alloc = int(float(r0["left_bt_scratch_allocated"]))
    act_bt_fus = int(float(r0["left_active_bt_fusion_x"]))
    act_slide_y = int(float(r0["left_active_slide_y"]))
    act_bidir = int(float(r0["left_active_bidir_h"]))

    if ev_prof != int(bool(profile)):
        raise RuntimeError(f"{folder.name}: events_profiled={ev_prof} != {profile}")
    if fast_q != (0 if profile else 1):
        raise RuntimeError(f"{folder.name}: fast_queue_active={fast_q} mismatch for profile={profile}")
    if act_ring != int(bool(ring)):
        raise RuntimeError(f"{folder.name}: active_ring={act_ring} != {ring}")
    if act_bt_fus != 16 or act_slide_y != 4 or act_bidir != 1:
        raise RuntimeError(
            f"{folder.name}: unexpected GPU kernel path bt_fus={act_bt_fus} slide_y={act_slide_y} bidir={act_bidir}"
        )

    if preset == "J8":
        if act_fmode != 1 or bts_alloc != 0:
            raise RuntimeError(
                f"{folder.name}: J8 requires fmode=1 and bt_scratch_allocated=0, got fmode={act_fmode}, bts={bts_alloc}"
            )
    elif preset in ("J5", "J5_GUARD_CHECK"):
        if act_fmode != 2 or bts_alloc != 1:
            raise RuntimeError(
                f"{folder.name}: {preset} requires fmode=2 and bt_scratch_allocated=1 (scratch guard!), "
                f"got fmode={act_fmode}, bts={bts_alloc}"
            )

    v23_list = obs.get("v23_active_configs", [])
    if not v23_list or v23_list[0].get("tile") != tile:
        raise RuntimeError(f"{folder.name}: v23_active_config tile mismatch: {v23_list}")

    return {
        "opencl_selected_device": sel_dev,
        "opencl_driver_version": obs.get("opencl_driver_version"),
        "opencl_device_version": obs.get("opencl_device_version"),
        "v24_active_config": obs.get("v24_active_config"),
        "v23_active_config": v23_list[0],
        "csv_verified_flags": {
            "events_profiled": ev_prof,
            "fast_queue_active": fast_q,
            "active_ring": act_ring,
            "active_fmode": act_fmode,
            "bt_scratch_allocated": bts_alloc,
        },
    }


def cmd_build_all(args: argparse.Namespace) -> None:
    out_root = Path(args.results_root).resolve()
    logs_dir = out_root / "build-logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    git_id = cm.git_worktree_identity(cm.ROOT)
    if not git_id["production_clean"]:
        raise RuntimeError(f"Production files are dirty: {git_id['production_dirty_entries']}")

    common_cmake_defs = [
        "-DCMAKE_BUILD_TYPE=Release",
        f"-Duav_nav_DIR={UAV_NAV_CMAKE_DIR}",
        "-DSGBM_V14_SHARE_WORKSPACE=ON",
        "-DSGBM_V14_REUSE_BT_SCRATCH=OFF",
        "-DSGBM_V15_REUSE_HORIZONTAL_S=ON",
        "-DSGBM_V15_REUSE_GPU_FEATURES=ON",
        "-DSGBM_V15_SHARE_CONTEXT=ON",
    ]

    def run_logged(name: str, argv: list[str]) -> dict[str, Any]:
        print(f"[BUILD] {name}: {' '.join(argv)}", flush=True)
        t0 = time.monotonic()
        p = subprocess.run(argv, capture_output=True, text=True, check=False)
        wall = time.monotonic() - t0
        log_path = logs_dir / f"{name}.log"
        log_path.write_text(f"$ {' '.join(argv)}\n\n--- STDOUT ---\n{p.stdout}\n--- STDERR ---\n{p.stderr}\n")
        if p.returncode != 0:
            raise RuntimeError(f"Build step {name} failed (rc={p.returncode}); see {log_path}")
        return {
            "command": argv,
            "wall_s": round(wall, 3),
            "log_path": str(log_path),
            "log_sha256": cm.sha256_file(log_path),
        }

    records: dict[str, Any] = {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "v24_git_identity": git_id,
        "steps": {},
    }

    # 1. Clean Release build of V2.4 production targets
    records["steps"]["v24_configure"] = run_logged(
        "v24-configure",
        ["cmake", "-S", str(cm.ROOT / "v1.5/source"), "-B", str(cm.BUILD_V24), *common_cmake_defs],
    )
    records["steps"]["v24_build"] = run_logged(
        "v24-build",
        ["cmake", "--build", str(cm.BUILD_V24), "--clean-first", f"-j{args.jobs}"],
    )
    records["steps"]["v24_build_sgm_micro"] = run_logged(
        "v24-build-sgm-micro",
        ["cmake", "--build", str(cm.BUILD_V24), "--target", "sgm_micro", f"-j{args.jobs}"],
    )

    # 2. Clean Release build of AI2 independent producer & deterministic contract test
    records["steps"]["ai2_configure"] = run_logged(
        "ai2-tools-configure",
        ["cmake", "-S", str(cm.TOOLS_DIR), "-B", str(cm.BUILD_AI2), *common_cmake_defs],
    )
    records["steps"]["ai2_build"] = run_logged(
        "ai2-tools-build",
        ["cmake", "--build", str(cm.BUILD_AI2), "--clean-first", f"-j{args.jobs}"],
    )

    # 3. Optional isolated clean build of V2.3 3035646 (via git archive, never touching V2.3 worktree!)
    if args.include_v23_ref:
        v23_src_extract = cm.ROOT / "experiment-build/v23-src-3035646"
        if v23_src_extract.exists():
            shutil.rmtree(v23_src_extract)
        v23_src_extract.mkdir(parents=True, exist_ok=True)
        tar_proc = subprocess.Popen(
            ["git", "-C", str(cm.ROOT), "archive", "--format=tar", V23_COMMIT],
            stdout=subprocess.PIPE,
        )
        subprocess.run(["tar", "-xf", "-", "-C", str(v23_src_extract)], stdin=tar_proc.stdout, check=True)
        if tar_proc.wait() != 0:
            raise RuntimeError(f"git archive {V23_COMMIT} failed")

        records["steps"]["v23_ref_configure"] = run_logged(
            "v23-ref-configure",
            [
                "cmake",
                "-S",
                str(v23_src_extract / "v1.5/source"),
                "-B",
                str(cm.BUILD_V23_REF),
                *common_cmake_defs,
            ],
        )
        records["steps"]["v23_ref_build"] = run_logged(
            "v23-ref-build",
            [
                "cmake",
                "--build",
                str(cm.BUILD_V23_REF),
                "--target",
                "custom_benchmark",
                "--clean-first",
                f"-j{args.jobs}",
            ],
        )
        records["v23_reference_commit"] = V23_COMMIT
        records["v23_cmake_cache"] = cm.parse_cmake_cache(cm.BUILD_V23_REF)
        records["v23_targets"] = cm.collect_target_hashes(cm.BUILD_V23_REF)

    records["v24_cmake_cache"] = cm.parse_cmake_cache(cm.BUILD_V24)
    records["v24_targets"] = cm.collect_target_hashes(cm.BUILD_V24)
    records["ai2_cmake_cache"] = cm.parse_cmake_cache(cm.BUILD_AI2)
    records["ai2_targets"] = cm.collect_target_hashes(cm.BUILD_AI2)

    manifest_path = out_root / "BUILD_MANIFEST.json"
    manifest_path.write_text(json.dumps(records, indent=2) + "\n")
    print(f"[BUILD COMPLETE] Manifest written to {manifest_path}", flush=True)


def cmd_verify_matrix(args: argparse.Namespace) -> None:
    out_root = Path(args.results_root).resolve()
    runs_dir = out_root / "verify-matrix/runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    dataset_info = cm.verify_dataset_integrity(cm.DEFAULT_DATA_DIR)
    gold_dir = out_root / "correctness/depth-golden-readonly"
    gold_before = cm.prepare_readonly_golden_copy(gold_dir)

    git_id = cm.git_worktree_identity(cm.ROOT)
    if not git_id["production_clean"]:
        raise RuntimeError(f"Production source dirty: {git_id['production_dirty_entries']}")
    v24_targets = cm.collect_target_hashes(cm.BUILD_V24)
    if "custom_benchmark" not in v24_targets:
        raise RuntimeError(f"custom_benchmark not built in {cm.BUILD_V24}")

    device_results: dict[str, Any] = {}
    accepted_tuples: list[str] = []

    for dev in args.devices:
        dev_cases: dict[str, Any] = {}
        try:
            env_base = cm.build_gpu_env(dev, "P1", profile=1, tile=32, ring=1, wg=16, preset="J8")
            for target in ("feature_correctness", "wta_correctness", "opencl_correctness", "v23_buffer_switch_test"):
                extra = (
                    ["--synthetic-only"]
                    if target == "opencl_correctness"
                    else [str(cm.DEFAULT_DATA_DIR)]
                    if target == "v23_buffer_switch_test"
                    else []
                )
                run_name = f"verify-{dev}-{target}"
                f = cm.execute_monitored(
                    runs_dir / run_name,
                    [str(cm.BUILD_V24 / target), *extra],
                    env_base,
                    args.affinity,
                    allow_verify_resume=args.resume,
                )
                dev_cases[run_name] = {
                    "scope": "kernel_and_buffer_lifecycle",
                    "folder": str(f),
                    "metadata_sha256": cm.sha256_file(f / "metadata.json"),
                    "stdout_sha256": cm.sha256_file(f / "stdout.csv"),
                    "stderr_sha256": cm.sha256_file(f / "stderr.log"),
                }

            for variant in cm.VARIANTS:
                for profile in (0, 1):
                    env_v = cm.build_gpu_env(dev, variant, profile=profile, tile=32, ring=1, wg=16, preset="J8")
                    # 1. Synthetic streaming T=3 intermediates (explicitly OpenClSgm scope, NOT adapter overlap!)
                    syn_name = f"verify-{dev}-{variant}-prof{profile}-synthetic"
                    f_syn = cm.execute_monitored(
                        runs_dir / syn_name,
                        [str(cm.BUILD_V24 / "sgm_correctness")],
                        {**env_v, "SGBM_CORRECTNESS_STREAMING": "1", "SGBM_STREAM_TILE": "3"},
                        args.affinity,
                        allow_verify_resume=args.resume,
                    )
                    dev_cases[syn_name] = {
                        "scope": "opencl_sgm_synthetic_intermediates_not_adapter_overlap",
                        "folder": str(f_syn),
                        "metadata_sha256": cm.sha256_file(f_syn / "metadata.json"),
                        "stdout_sha256": cm.sha256_file(f_syn / "stdout.csv"),
                        "stderr_sha256": cm.sha256_file(f_syn / "stderr.log"),
                    }

                    # 2. Full StereoDepthAdapter hover70 continuous 70-frame golden verification
                    hov_name = f"verify-{dev}-{variant}-prof{profile}-hover70"
                    f_hov = cm.execute_monitored(
                        runs_dir / hov_name,
                        benchmark_argv(cm.BUILD_V24 / "custom_benchmark", cm.DEFAULT_DATA_DIR, 4, 0, 70),
                        {**env_v, "SGBM_Q4_DIR": str(gold_dir)},
                        args.affinity,
                        allow_verify_resume=args.resume,
                    )
                    verified_cfg = assert_hover_active_config(
                        f_hov, dev, variant, profile, tile=32, ring=1, preset="J8", expect_v24_trace=True
                    )
                    dev_cases[hov_name] = {
                        "scope": "full_stereo_depth_adapter_hover70_golden_140",
                        "folder": str(f_hov),
                        "verified_active_config": verified_cfg,
                        "metadata_sha256": cm.sha256_file(f_hov / "metadata.json"),
                        "stdout_sha256": cm.sha256_file(f_hov / "stdout.csv"),
                        "stderr_sha256": cm.sha256_file(f_hov / "stderr.log"),
                    }
                accepted_tuples.append(cm.config_tuple_key(dev, "J8", 32, 1, 16, variant))

            # Full hover35 GPU intermediate volume check
            inter_name = f"verify-{dev}-hover35-intermediates"
            env_inter = cm.build_gpu_env(dev, "P3", profile=1, tile=32, ring=1, wg=16, preset="J8")
            f_int = cm.execute_monitored(
                runs_dir / inter_name,
                [str(cm.BUILD_V24 / "sgm_correctness"), str(cm.DEFAULT_DATA_DIR)],
                {**env_inter, "SGBM_CORRECTNESS_STREAMING": "1"},
                args.affinity,
                allow_verify_resume=args.resume,
            )
            dev_cases[inter_name] = {
                "scope": "opencl_sgm_hover35_full_intermediates",
                "folder": str(f_int),
                "metadata_sha256": cm.sha256_file(f_int / "metadata.json"),
                "stdout_sha256": cm.sha256_file(f_int / "stdout.csv"),
                "stderr_sha256": cm.sha256_file(f_int / "stderr.log"),
            }
            device_results[dev] = {"passed": True, "case_count": len(dev_cases), "cases": dev_cases}
        except Exception as exc:
            device_results[dev] = {"passed": False, "error": str(exc), "cases": dev_cases}
            if not args.continue_other_devices:
                cm.assert_golden_unchanged(gold_dir, gold_before)
                raise

    gold_after = cm.assert_golden_unchanged(gold_dir, gold_before)
    passed_devs = [d for d, r in device_results.items() if r.get("passed") is True]

    matrix_doc = {
        "schema": "sgbm-v24-ai2-gpu-verify-matrix-v1",
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "full_acceptance": False,
        "coverage_scope": "existing GPU correctness matrix only (GPU_ACCEPTANCE.json requires fault/lifecycle + V23 cross-check)",
        "git_identity": git_id,
        "v24_targets": v24_targets,
        "dataset": dataset_info,
        "golden_file_count": len(gold_after),
        "golden_unchanged": True,
        "devices_passed": passed_devs,
        "device_results": device_results,
        "matrix_verified_config_tuples": sorted(set(accepted_tuples)),
        "pending_for_full_acceptance": [
            k for k in cm.REQUIRED_ACCEPTANCE_COVERAGE if k != "existing_gpu_matrix"
        ],
    }
    matrix_path = out_root / "GPU_VERIFY_MATRIX.json"
    matrix_path.write_text(json.dumps(matrix_doc, indent=2) + "\n")
    print(
        f"[MATRIX DONE] {matrix_path} passed_devices={passed_devs}. "
        f"GPU_ACCEPTANCE.json NOT yet generated.",
        flush=True,
    )


def cmd_verify_extra_configs(args: argparse.Namespace) -> None:
    """Verify non-default (device, preset, tile, ring, wg, variant) tuples on 70-frame hover35
    with 140-file golden + active config checks (including J5 scratch guard!) before benchmarking.
    """
    out_root = Path(args.results_root).resolve()
    runs_dir = out_root / "verify-extra-configs/runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    gold_dir = out_root / "correctness/depth-golden-readonly"
    gold_before = cm.prepare_readonly_golden_copy(gold_dir)

    extra_path = out_root / "GPU_EXTRA_CONFIG_VERIFY.json"
    existing = json.loads(extra_path.read_text()) if extra_path.is_file() else {"records": [], "verified_tuples": []}
    git_id = cm.git_worktree_identity(cm.ROOT)
    exe = cm.BUILD_V24 / "custom_benchmark"
    exe_sha = cm.sha256_file(exe)

    # If preset is J5 on Intel, also run J5_GUARD_CHECK first to prove OMIT_BT_SCRATCH=1 still keeps scratch!
    presets_to_run = [args.preset]
    if args.preset == "J5":
        presets_to_run = ["J5_GUARD_CHECK", "J5"]

    for preset_cur in presets_to_run:
        for variant in args.variants:
            run_name = (
                f"verify-extra-{args.device}-{preset_cur}-T{args.tile}-R{args.ring}-WG{args.wg}-{variant}"
            )
            env = cm.build_gpu_env(
                args.device,
                variant,
                profile=0,
                tile=args.tile,
                ring=args.ring,
                wg=args.wg,
                preset=preset_cur,
            )
            f = cm.execute_monitored(
                runs_dir / run_name,
                benchmark_argv(exe, cm.DEFAULT_DATA_DIR, 4, 0, 70),
                {**env, "SGBM_Q4_DIR": str(gold_dir)},
                args.affinity,
                allow_verify_resume=args.resume,
            )
            verified_cfg = assert_hover_active_config(
                f,
                args.device,
                variant,
                profile=0,
                tile=args.tile,
                ring=args.ring,
                preset=preset_cur,
                expect_v24_trace=True,
            )
            tkey = cm.config_tuple_key(
                args.device, preset_cur, args.tile, args.ring, args.wg, variant
            )
            existing["records"].append(
                {
                    "tuple_key": tkey,
                    "git_head": git_id["git_head"],
                    "executable_sha256": exe_sha,
                    "folder": str(f),
                    "verified_active_config": verified_cfg,
                    "metadata_sha256": cm.sha256_file(f / "metadata.json"),
                }
            )
            if tkey not in existing["verified_tuples"]:
                existing["verified_tuples"].append(tkey)

    cm.assert_golden_unchanged(gold_dir, gold_before)
    extra_path.write_text(json.dumps(existing, indent=2) + "\n")
    print(f"[EXTRA VERIFY DONE] Updated {extra_path}", flush=True)


def cmd_verify_v23_crosscheck(args: argparse.Namespace) -> None:
    """Run independent clean-built V2.3 (3035646) custom_benchmark vs V2.4 (G) P0 on hover70
    with identical inputs, J8/T32/Ring1/WG16 config, and 140 golden files, proving zero regression.
    """
    out_root = Path(args.results_root).resolve()
    runs_dir = out_root / "verify-v23-crosscheck/runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    gold_dir = out_root / "correctness/depth-golden-readonly"
    gold_before = cm.prepare_readonly_golden_copy(gold_dir)

    v23_exe = (cm.BUILD_V23_REF / "custom_benchmark").resolve()
    v24_exe = (cm.BUILD_V24 / "custom_benchmark").resolve()
    if not v23_exe.is_file() or not v24_exe.is_file():
        raise RuntimeError("Both V2.3 reference and V2.4 custom_benchmark binaries must be built first")

    git_id = cm.git_worktree_identity(cm.ROOT)
    dev_reports: dict[str, Any] = {}

    for dev in args.devices:
        env = cm.build_gpu_env(dev, "P0", profile=0, tile=32, ring=1, wg=16, preset="J8")
        env_gold = {**env, "SGBM_Q4_DIR": str(gold_dir)}

        f_v23 = cm.execute_monitored(
            runs_dir / f"crosscheck-{dev}-V23-3035646-hover70",
            benchmark_argv(v23_exe, cm.DEFAULT_DATA_DIR, 4, 0, 70),
            env_gold,
            args.affinity,
            allow_verify_resume=args.resume,
        )
        cfg_v23 = assert_hover_active_config(
            f_v23, dev, "P0", profile=0, tile=32, ring=1, preset="J8", expect_v24_trace=False
        )

        f_v24 = cm.execute_monitored(
            runs_dir / f"crosscheck-{dev}-V24-P0-hover70",
            benchmark_argv(v24_exe, cm.DEFAULT_DATA_DIR, 4, 0, 70),
            env_gold,
            args.affinity,
            allow_verify_resume=args.resume,
        )
        cfg_v24 = assert_hover_active_config(
            f_v24, dev, "P0", profile=0, tile=32, ring=1, preset="J8", expect_v24_trace=True
        )

        rows_23 = cm.parse_benchmark_csv(f_v23)
        rows_24 = cm.parse_benchmark_csv(f_v24)
        if len(rows_23) != 70 or len(rows_24) != 70:
            raise RuntimeError(f"Expected 70 frames on {dev}")

        exact_cols = [
            "sampled",
            "matched",
            "valid",
            "left_positive",
            "right_outside",
            "lr_candidates",
            "lr_rejected",
            "left_device_bytes",
            "right_device_bytes",
            "left_launches",
            "right_launches",
        ]
        for idx, (r23, r24) in enumerate(zip(rows_23, rows_24)):
            for c in exact_cols:
                if int(float(r23[c])) != int(float(r24[c])):
                    raise RuntimeError(
                        f"{dev} frame {idx} column {c} mismatch: V23={r23[c]} vs V24_P0={r24[c]}"
                    )

        dev_reports[dev] = {
            "passed": True,
            "frames_compared": 70,
            "golden_140_exact": True,
            "per_frame_counts_and_device_bytes_identical": True,
            "v23_run": {
                "folder": str(f_v23),
                "executable_path": str(v23_exe),
                "executable_sha256": cm.sha256_file(v23_exe),
                "active_config": cfg_v23,
                "metadata_sha256": cm.sha256_file(f_v23 / "metadata.json"),
                "stdout_sha256": cm.sha256_file(f_v23 / "stdout.csv"),
            },
            "v24_p0_run": {
                "folder": str(f_v24),
                "executable_path": str(v24_exe),
                "executable_sha256": cm.sha256_file(v24_exe),
                "active_config": cfg_v24,
                "metadata_sha256": cm.sha256_file(f_v24 / "metadata.json"),
                "stdout_sha256": cm.sha256_file(f_v24 / "stdout.csv"),
            },
        }

    cm.assert_golden_unchanged(gold_dir, gold_before)
    doc = {
        "schema": "sgbm-v24-ai2-v23-crosscheck-v1",
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "v23_commit": V23_COMMIT,
        "v24_git_head": git_id["git_head"],
        "v23_executable_sha256": cm.sha256_file(v23_exe),
        "v24_executable_sha256": cm.sha256_file(v24_exe),
        "devices_passed": sorted(dev_reports.keys()),
        "device_reports": dev_reports,
    }
    out_path = out_root / "V23_CROSSCHECK.json"
    out_path.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"[V23 CROSSCHECK PASS] {out_path}", flush=True)


def cmd_certify_acceptance(args: argparse.Namespace) -> None:
    """Automatically validate ALL required evidence and generate GPU_ACCEPTANCE.json.
    Never sets coverage=True without cryptographic/file-level proof matching current HEAD G.
    """
    out_root = Path(args.results_root).resolve()
    git_id = cm.git_worktree_identity(cm.ROOT)
    if not git_id["production_clean"]:
        raise RuntimeError(
            f"Cannot certify acceptance with dirty production source: {git_id['production_dirty_entries']}"
        )

    build_manifest_path = out_root / "BUILD_MANIFEST.json"
    matrix_path = out_root / "GPU_VERIFY_MATRIX.json"
    v23_path = out_root / "V23_CROSSCHECK.json"
    ai1_safety_path = Path(args.ai1_safety_manifest).resolve()
    host_diag_path = Path(args.host_diag_json).resolve()

    for req_p in (build_manifest_path, matrix_path, v23_path, ai1_safety_path, host_diag_path):
        if not req_p.is_file():
            raise RuntimeError(f"Missing required evidence file for certification: {req_p}")

    build_manifest = json.loads(build_manifest_path.read_text())
    matrix = json.loads(matrix_path.read_text())
    v23_cc = json.loads(v23_path.read_text())
    ai1_safety = json.loads(ai1_safety_path.read_text())
    host_diag = json.loads(host_diag_path.read_text())

    v24_targets = cm.collect_target_hashes(cm.BUILD_V24)
    ai2_targets = cm.collect_target_hashes(cm.BUILD_AI2)
    v23_targets = cm.collect_target_hashes(cm.BUILD_V23_REF)
    bench_sha = v24_targets["custom_benchmark"]["sha256"]

    # Verify matrix identity matches current HEAD G and binary SHA256
    if (
        matrix.get("git_identity", {}).get("git_head") != git_id["git_head"]
        or matrix.get("v24_targets", {}).get("custom_benchmark", {}).get("sha256") != bench_sha
    ):
        raise RuntimeError("GPU_VERIFY_MATRIX.json does not match current HEAD G or custom_benchmark SHA256")

    if (
        v23_cc.get("v24_git_head") != git_id["git_head"]
        or v23_cc.get("v24_executable_sha256") != bench_sha
    ):
        raise RuntimeError("V23_CROSSCHECK.json does not match current HEAD G or custom_benchmark SHA256")

    # Verify AI1 safety & AI2 rerun evidence matches production source hashes of G
    if ai1_safety.get("verified_against_git_head") != git_id["git_head"]:
        raise RuntimeError(
            f"AI1 safety manifest git_head ({ai1_safety.get('verified_against_git_head')}) != {git_id['git_head']}"
        )
    if ai1_safety.get("production_sources_sha256") != git_id["production_sources_sha256"]:
        raise RuntimeError("AI1 safety manifest production source hashes do not match current worktree G")

    # Collect accepted tuples (matrix + any extra verified configs matching G & bench_sha)
    accepted_tuples = set(matrix.get("matrix_verified_config_tuples", []))
    extra_path = out_root / "GPU_EXTRA_CONFIG_VERIFY.json"
    extra_sha = None
    if extra_path.is_file():
        extra_sha = cm.sha256_file(extra_path)
        extra_doc = json.loads(extra_path.read_text())
        for rec in extra_doc.get("records", []):
            if rec.get("git_head") == git_id["git_head"] and rec.get("executable_sha256") == bench_sha:
                accepted_tuples.add(rec["tuple_key"])

    # Per-device evaluation (never synthesize a fake combined pass if a device failed!)
    safety_by_dev = ai1_safety.get("device_coverage", {})
    device_acceptance: dict[str, Any] = {}
    fully_accepted_devices: list[str] = []

    for dev in args.devices:
        m_ok = dev in matrix.get("devices_passed", [])
        v23_ok = dev in v23_cc.get("devices_passed", [])
        dev_cov = safety_by_dev.get(dev, {})
        fault_ok = dev_cov.get("gpu_fault_injection_and_transfer_drain") is True
        worker_ok = dev_cov.get("worker_fault_injection_with_gpu_adapter") is True
        life_ok = dev_cov.get("overlap_adapter_resolution_and_lifecycle_changes") is True

        # Also verify every referenced rerun log file in dev_cov actually exists and matches SHA256!
        evidence_logs_ok = True
        for log_entry in dev_cov.get("verified_logs", []):
            lp = Path(log_entry["path"])
            if not lp.is_file() or cm.sha256_file(lp) != log_entry["sha256"] or log_entry.get("exit_code") != 0:
                evidence_logs_ok = False
                break

        cov = {
            "existing_gpu_matrix": m_ok,
            "gpu_fault_injection_and_transfer_drain": fault_ok and evidence_logs_ok,
            "worker_fault_injection_with_gpu_adapter": worker_ok and evidence_logs_ok,
            "overlap_adapter_resolution_and_lifecycle_changes": life_ok and evidence_logs_ok,
            "original_v23_binary_crosscheck": v23_ok,
        }
        dev_pass = all(cov.values())
        if dev_pass:
            fully_accepted_devices.append(dev)
        device_acceptance[dev] = {
            "accepted": dev_pass,
            "coverage": cov,
            "safety_evidence_logs": dev_cov.get("verified_logs", []),
        }

    if not fully_accepted_devices:
        raise RuntimeError(
            f"Zero devices satisfied full GPU acceptance requirements: {json.dumps(device_acceptance, indent=2)}"
        )

    all_requested_ok = set(args.devices) == set(fully_accepted_devices)
    # Top-level coverage reflects intersection across accepted devices; per-device status is explicit.
    common_coverage = {
        k: all(device_acceptance[d]["coverage"][k] for d in fully_accepted_devices)
        for k in cm.REQUIRED_ACCEPTANCE_COVERAGE
    }

    stamp = {
        "schema": "sgbm-v24-ai2-gpu-acceptance-v1",
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "generated_by": str(Path(__file__).resolve()),
        "full_acceptance": len(fully_accepted_devices) > 0 and all(common_coverage.values()),
        "dual_platform_complete": ("RTX" in fully_accepted_devices and "Intel" in fully_accepted_devices),
        "all_requested_devices_accepted": all_requested_ok,
        "requested_devices": args.devices,
        "devices": fully_accepted_devices,
        "device_acceptance": device_acceptance,
        "coverage": common_coverage,
        "git_identity": git_id,
        "build_manifest_sha256": cm.sha256_file(build_manifest_path),
        "v24_cmake_cache": build_manifest.get("v24_cmake_cache", {}),
        "binary_sha256": bench_sha,
        "v24_targets": v24_targets,
        "ai2_targets": ai2_targets,
        "v23_reference": {
            "commit": V23_COMMIT,
            "targets": v23_targets,
            "crosscheck_json": str(v23_path),
            "crosscheck_sha256": cm.sha256_file(v23_path),
        },
        "host_diagnostics": {
            "path": str(host_diag_path),
            "sha256": cm.sha256_file(host_diag_path),
            "opencl_loaders": host_diag.get("opencl_loaders", []),
        },
        "dataset": matrix.get("dataset"),
        "golden_manifest_sha256": cm.sha256_file(cm.CANONICAL_MANIFEST_PATH),
        "verify_matrix_json": str(matrix_path),
        "verify_matrix_sha256": cm.sha256_file(matrix_path),
        "extra_config_verify_sha256": extra_sha,
        "ai1_safety_manifest_json": str(ai1_safety_path),
        "ai1_safety_manifest_sha256": cm.sha256_file(ai1_safety_path),
        "accepted_config_tuples": sorted(
            t for t in accepted_tuples if t.split("|", 1)[0] in fully_accepted_devices
        ),
    }
    stamp_path = out_root / "GPU_ACCEPTANCE.json"
    stamp_path.write_text(json.dumps(stamp, indent=2) + "\n")
    # Also mirror to host-v24 compatible path if needed by v2.4-tools/run_v24.py
    print(
        f"[ACCEPTANCE CERTIFIED] {stamp_path} accepted_devices={fully_accepted_devices} "
        f"dual_platform_complete={stamp['dual_platform_complete']}",
        flush=True,
    )


def verify_production_identity_matches_stamp(
    stamp: dict[str, Any],
    git_id: dict[str, Any],
    build_v24_dir: Path,
) -> dict[str, Any]:
    """Verify production algorithm/build/target identity against GPU_ACCEPTANCE.json.
    - Production files must always be clean.
    - If git_head advanced (e.g. tool/report revision commit H after production freeze G),
      NEVER simply bypass HEAD: strictly require non-empty exact match of ALL production source
      hashes, OpenCL kernel hashes, CMakeLists.txt hash, CMake cache options, and ALL v24_targets
      executable SHA256s!
    """
    if not git_id["production_clean"]:
        raise RuntimeError("Performance gate blocked: production source tree is dirty")

    stamp_git = stamp.get("git_identity", {})
    stamp_head = stamp_git.get("git_head")
    cur_head = git_id["git_head"]

    bench_path = build_v24_dir / "custom_benchmark"
    if not bench_path.is_file():
        raise RuntimeError(f"Performance gate blocked: missing {bench_path}")
    bench_sha = cm.sha256_file(bench_path)
    if stamp.get("binary_sha256") != bench_sha:
        raise RuntimeError("Performance gate blocked: custom_benchmark SHA256 changed since acceptance")

    # Even an unchanged HEAD does not prove untracked source/build outputs are
    # unchanged. Apply the same complete identity checks in both cases.
    stamp_srcs = stamp_git.get("production_sources_sha256")
    stamp_kerns = stamp_git.get("kernels_sha256")
    stamp_cmake_sha = stamp_git.get("cmake_lists_sha256")
    stamp_cache = stamp.get("v24_cmake_cache")
    stamp_targets = stamp.get("v24_targets")

    if (
        not isinstance(stamp_srcs, dict)
        or not stamp_srcs
        or not isinstance(stamp_kerns, dict)
        or not stamp_kerns
        or not stamp_cmake_sha
        or not isinstance(stamp_cache, dict)
        or not stamp_cache
        or not isinstance(stamp_targets, dict)
        or not stamp_targets
    ):
        raise RuntimeError(
            "Performance gate blocked: GPU_ACCEPTANCE.json git_head differs and lacks full production/target hashes"
        )

    if stamp_srcs != git_id["production_sources_sha256"]:
        raise RuntimeError("Performance gate blocked: production_sources_sha256 changed since acceptance freeze")
    if stamp_kerns != git_id["kernels_sha256"]:
        raise RuntimeError("Performance gate blocked: OpenCL kernel SHA256 changed since acceptance freeze")
    if stamp_cmake_sha != git_id["cmake_lists_sha256"]:
        raise RuntimeError("Performance gate blocked: CMakeLists.txt SHA256 changed since acceptance freeze")

    cur_cache = cm.parse_cmake_cache(build_v24_dir)
    if cur_cache != stamp_cache:
        raise RuntimeError("Performance gate blocked: v24 CMake cache configuration changed since acceptance freeze")

    cur_targets = cm.collect_target_hashes(build_v24_dir)
    if set(cur_targets.keys()) != set(stamp_targets.keys()):
        raise RuntimeError("Performance gate blocked: set of v24 target binaries changed since acceptance freeze")
    for tname, tmeta in stamp_targets.items():
        if cur_targets[tname]["sha256"] != tmeta["sha256"]:
            raise RuntimeError(f"Performance gate blocked: target {tname} SHA256 changed since acceptance freeze")

    return {
        "head_mode": ("exact_head_with_verified_production_identity" if cur_head == stamp_head
                      else "tool_or_doc_commit_with_verified_identical_production_identity"),
        "production_freeze_head": stamp_head,
        "current_head": cur_head,
        "verified_source_files": len(stamp_srcs),
        "verified_targets": len(stamp_targets),
    }


def require_acceptance_gate(
    out_root: Path,
    device: str | None,
    required_tuple: str | None = None,
) -> dict[str, Any]:
    stamp_path = out_root / "GPU_ACCEPTANCE.json"
    if not stamp_path.is_file():
        raise RuntimeError(f"Performance gate blocked: missing {stamp_path}")
    stamp = json.loads(stamp_path.read_text())
    git_id = cm.git_worktree_identity(cm.ROOT)
    verify_production_identity_matches_stamp(stamp, git_id, cm.BUILD_V24)

    if stamp.get("full_acceptance") is not True:
        raise RuntimeError("Performance gate blocked: full_acceptance is not True")

    if device is not None:
        dev_rec = stamp.get("device_acceptance", {}).get(device, {})
        if dev_rec.get("accepted") is not True or not all(
            dev_rec.get("coverage", {}).get(k) is True for k in cm.REQUIRED_ACCEPTANCE_COVERAGE
        ):
            raise RuntimeError(f"Performance gate blocked: device {device} has not passed full GPU acceptance")

    if required_tuple is not None:
        if required_tuple not in set(stamp.get("accepted_config_tuples", [])):
            raise RuntimeError(
                f"Configuration '{required_tuple}' is outside verified acceptance scope! "
                f"Run verify-extra-configs first."
            )
    return stamp


def parse_candidate_spec(spec: str, default_device: str) -> dict[str, Any]:
    """Parse candidate strings for paired ABBA / screening:
    - 'P0', 'P1', 'P2', 'P3' -> V2.4 GPU J8 T32 R1 WG16 Prof0 threads=4
    - 'GPU:<Preset>:T<tile>:R<ring>:WG<wg>:<Variant>' (e.g. 'GPU:J8:T64:R1:WG16:P3' or 'GPU:J5:T32:R1:WG16:P1')
    - 'V23_REF:J8:T32:R1:WG16' -> Independent V2.3 (3035646) binary!
    - 'OPENCV:<threads>T' (e.g. 'OPENCV:1T', 'OPENCV:2T', 'OPENCV:4T')
    """
    if spec in cm.VARIANTS:
        return {
            "kind": "v24_gpu",
            "label": f"{spec}_J8_T32_R1",
            "device": default_device,
            "preset": "J8",
            "tile": 32,
            "ring": 1,
            "wg": 16,
            "variant": spec,
            "threads": 4,
            "exe": cm.BUILD_V24 / "custom_benchmark",
            "tuple_key": cm.config_tuple_key(default_device, "J8", 32, 1, 16, spec),
        }
    if spec.startswith("GPU:"):
        _, preset, t_s, r_s, wg_s, variant = spec.split(":")
        tile = int(t_s.lstrip("Tt"))
        ring = int(r_s.lstrip("Rr"))
        wg = int(wg_s.upper().lstrip("WG"))
        return {
            "kind": "v24_gpu",
            "label": f"{variant}_{preset}_T{tile}_R{ring}_WG{wg}",
            "device": default_device,
            "preset": preset,
            "tile": tile,
            "ring": ring,
            "wg": wg,
            "variant": variant,
            "threads": 4,
            "exe": cm.BUILD_V24 / "custom_benchmark",
            "tuple_key": cm.config_tuple_key(default_device, preset, tile, ring, wg, variant),
        }
    if spec.startswith("V23_REF"):
        parts = spec.split(":")
        preset = parts[1] if len(parts) > 1 else "J8"
        tile = int(parts[2].lstrip("Tt")) if len(parts) > 2 else 32
        ring = int(parts[3].lstrip("Rr")) if len(parts) > 3 else 1
        wg = int(parts[4].upper().lstrip("WG")) if len(parts) > 4 else 16
        return {
            "kind": "v23_gpu",
            "label": f"V23_{preset}_T{tile}_R{ring}",
            "device": default_device,
            "preset": preset,
            "tile": tile,
            "ring": ring,
            "wg": wg,
            "variant": "P0",
            "threads": 4,
            "exe": cm.BUILD_V23_REF / "custom_benchmark",
            "tuple_key": cm.config_tuple_key(default_device, preset, tile, ring, wg, "P0"),
        }
    if spec.startswith("OPENCV:"):
        t_str = spec.split(":", 1)[1].rstrip("Tt")
        threads = int(t_str)
        return {
            "kind": "opencv_cpu",
            "label": f"OpenCV_3WAY_{threads}T",
            "device": None,
            "threads": threads,
            "exe": cm.BUILD_V24 / "custom_benchmark",
            "tuple_key": None,
        }
    raise ValueError(f"Unrecognized candidate spec: {spec}")


def make_candidate_invocation(
    cand: dict[str, Any],
    warmup: int,
    frames: int,
    profile: int = 0,
) -> tuple[list[str], dict[str, str]]:
    if cand["kind"] in ("v24_gpu", "v23_gpu"):
        env = cm.build_gpu_env(
            cand["device"],
            cand["variant"],
            profile=profile,
            tile=cand["tile"],
            ring=cand["ring"],
            wg=cand["wg"],
            preset=cand["preset"],
        )
        if cand["kind"] == "v23_gpu":
            env.pop("V24_SPECKLE_OPT", None)
            env.pop("V24_CPU_GPU_OVERLAP", None)
        argv = benchmark_argv(cand["exe"], cm.DEFAULT_DATA_DIR, cand["threads"], warmup, frames, "gpu_stream")
        return argv, env
    if cand["kind"] == "opencv_cpu":
        env = {
            **cm.clean_env(),
            "SGBM_PROFILE": str(int(bool(profile))),
            "OPENBLAS_NUM_THREADS": "1",
        }
        argv = benchmark_argv(cand["exe"], cm.DEFAULT_DATA_DIR, cand["threads"], warmup, frames, "opencv")
        return argv, env
    raise ValueError(cand["kind"])


def cmd_run_screen(args: argparse.Namespace) -> None:
    """Short screening (e.g. 5+20) in fixed order for GPU P0..P3 or OpenCV 1/2/4T."""
    out_root = Path(args.results_root).resolve()
    camp_dir = out_root / "campaigns" / args.campaign_id
    if camp_dir.exists():
        raise RuntimeError(f"Refusing to overwrite existing campaign: {camp_dir}")

    specs = [parse_candidate_spec(s, args.device) for s in args.specs]
    for c in specs:
        if c["device"] is not None:
            require_acceptance_gate(out_root, c["device"], c["tuple_key"])
        else:
            # OpenCV screening in same campaign still requires valid build identity
            require_acceptance_gate(out_root, None, None)

    camp_dir.mkdir(parents=True, exist_ok=False)
    results = []
    with cm.GLOBAL_LOCK:
        for idx, c in enumerate(specs):
            run_name = f"{idx:02d}-{args.device if c['device'] else 'CPU'}-{c['label']}-w{args.warmup}-n{args.frames}-prof{args.profile}"
            argv, env = make_candidate_invocation(c, args.warmup, args.frames, profile=args.profile)
            folder = cm.execute_monitored(
                camp_dir / "runs" / run_name,
                argv,
                env,
                args.affinity,
                allow_verify_resume=False,
            )
            if c["kind"] in ("v24_gpu", "v23_gpu"):
                assert_hover_active_config(
                    folder,
                    c["device"],
                    c["variant"],
                    args.profile,
                    c["tile"],
                    c["ring"],
                    c["preset"],
                    expect_v24_trace=(c["kind"] == "v24_gpu"),
                )
            summ = cm.summarize_benchmark_run(folder, expected_frames=args.frames)
            summ["candidate_spec"] = args.specs[idx]
            summ["diagnostic_profile1_only"] = bool(args.profile)
            results.append(summ)
            print(
                f"[SCREEN] {run_name}: proc_mean={summ['processing_ms']['mean']:.3f}ms "
                f"p99={summ['processing_ms']['p99']:.3f}ms cpu={summ['cpu_ms']['mean']:.3f}ms",
                flush=True,
            )

    out_json = camp_dir / "screen_summary.json"
    out_json.write_text(
        json.dumps(
            {
                "campaign_id": args.campaign_id,
                "device": args.device,
                "affinity": args.affinity,
                "warmup": args.warmup,
                "frames": args.frames,
                "profile": args.profile,
                "diagnostic_profile1_excluded_from_production_tables": bool(args.profile),
                "runs": results,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"[SCREEN COMPLETE] {out_json}", flush=True)


def cmd_run_abba(args: argparse.Namespace) -> None:
    """Paired ABBA block [A1, B1, B2, A2] under ONE continuous exclusive GPU flock!"""
    if args.profile != 0 and not args.allow_diagnostic_profile1:
        raise RuntimeError("Production ABBA comparisons must use --profile 0")
    out_root = Path(args.results_root).resolve()
    camp_dir = out_root / "campaigns" / args.campaign_id
    if camp_dir.exists():
        raise RuntimeError(f"Refusing to overwrite existing campaign: {camp_dir}")

    cand_a = parse_candidate_spec(args.spec_a, args.device)
    cand_b = parse_candidate_spec(args.spec_b, args.device)
    for c in (cand_a, cand_b):
        if c["device"] is not None:
            require_acceptance_gate(out_root, c["device"], c["tuple_key"])
        else:
            require_acceptance_gate(out_root, None, None)

    camp_dir.mkdir(parents=True, exist_ok=False)
    legs = [("A1", cand_a), ("B1", cand_b), ("B2", cand_b), ("A2", cand_a)]
    leg_summaries: dict[str, dict[str, Any]] = {}
    leg_rows: dict[str, list[dict[str, str]]] = {}

    # Hold GLOBAL_LOCK continuously across the entire 4-leg ABBA block!
    with cm.GLOBAL_LOCK:
        block_t0 = time.monotonic()
        for leg_id, c in legs:
            dev_tag = c["device"] if c["device"] else "CPU"
            run_name = f"{leg_id}-{dev_tag}-{c['label']}-w{args.warmup}-n{args.frames}"
            argv, env = make_candidate_invocation(c, args.warmup, args.frames, profile=args.profile)
            folder = cm.execute_monitored(
                camp_dir / "runs" / run_name,
                argv,
                env,
                args.affinity,
                allow_verify_resume=False,
            )
            if c["kind"] in ("v24_gpu", "v23_gpu"):
                assert_hover_active_config(
                    folder,
                    c["device"],
                    c["variant"],
                    args.profile,
                    c["tile"],
                    c["ring"],
                    c["preset"],
                    expect_v24_trace=(c["kind"] == "v24_gpu"),
                )
            summ = cm.summarize_benchmark_run(folder, expected_frames=args.frames)
            leg_summaries[leg_id] = summ
            leg_rows[leg_id] = cm.parse_benchmark_csv(folder)
        block_wall_s = time.monotonic() - block_t0

    def pool_metric(l1: str, l2: str, col_name: str) -> dict[str, Any] | None:
        if col_name not in leg_rows[l1][0] or col_name not in leg_rows[l2][0]:
            return None
        vals = [float(r[col_name]) for r in leg_rows[l1]] + [float(r[col_name]) for r in leg_rows[l2]]
        return cm.stat_dict(vals)

    def pool_speckle(l1: str, l2: str) -> dict[str, Any] | None:
        vals = [
            float(r["left_speckle_ms"]) + float(r["right_speckle_ms"])
            for r in (*leg_rows[l1], *leg_rows[l2])
        ]
        return cm.stat_dict(vals)

    pooled_a = {
        "spec": args.spec_a,
        "label": cand_a["label"],
        "total_frames": len(leg_rows["A1"]) + len(leg_rows["A2"]),
        "processing_ms": pool_metric("A1", "A2", "processing_ms"),
        "cpu_ms": pool_metric("A1", "A2", "cpu_ms"),
        "speckle_pair_ms": pool_speckle("A1", "A2"),
        "worker_wait_ms": pool_metric("A1", "A2", "worker_wait_ms"),
        "host_overlap_ms": pool_metric("A1", "A2", "host_overlap_ms"),
        "actual_gpu_overlap_ms": None,
        "leg_drift_A2_minus_A1_ms": (
            leg_summaries["A2"]["processing_ms"]["mean"]
            - leg_summaries["A1"]["processing_ms"]["mean"]
        ),
        "device_mib": max(leg_summaries["A1"]["device_mib"], leg_summaries["A2"]["device_mib"]),
        "peak_rss_mib_max": max(
            x for x in (leg_summaries["A1"]["peak_rss_mib"], leg_summaries["A2"]["peak_rss_mib"]) if x is not None
        ),
        "sampled_max_pss_mib_not_exact_peak": max(
            (
                x
                for x in (
                    leg_summaries["A1"]["sampled_max_pss_mib_not_exact_peak"],
                    leg_summaries["A2"]["sampled_max_pss_mib_not_exact_peak"],
                )
                if x is not None
            ),
            default=None,
        ),
    }
    pooled_b = {
        "spec": args.spec_b,
        "label": cand_b["label"],
        "total_frames": len(leg_rows["B1"]) + len(leg_rows["B2"]),
        "processing_ms": pool_metric("B1", "B2", "processing_ms"),
        "cpu_ms": pool_metric("B1", "B2", "cpu_ms"),
        "speckle_pair_ms": pool_speckle("B1", "B2"),
        "worker_wait_ms": pool_metric("B1", "B2", "worker_wait_ms"),
        "host_overlap_ms": pool_metric("B1", "B2", "host_overlap_ms"),
        "actual_gpu_overlap_ms": None,
        "leg_drift_B2_minus_B1_ms": (
            leg_summaries["B2"]["processing_ms"]["mean"]
            - leg_summaries["B1"]["processing_ms"]["mean"]
        ),
        "device_mib": max(leg_summaries["B1"]["device_mib"], leg_summaries["B2"]["device_mib"]),
        "peak_rss_mib_max": max(
            x for x in (leg_summaries["B1"]["peak_rss_mib"], leg_summaries["B2"]["peak_rss_mib"]) if x is not None
        ),
        "sampled_max_pss_mib_not_exact_peak": max(
            (
                x
                for x in (
                    leg_summaries["B1"]["sampled_max_pss_mib_not_exact_peak"],
                    leg_summaries["B2"]["sampled_max_pss_mib_not_exact_peak"],
                )
                if x is not None
            ),
            default=None,
        ),
    }

    delta = {
        "B_minus_A_processing_mean_ms": pooled_b["processing_ms"]["mean"] - pooled_a["processing_ms"]["mean"],
        "B_minus_A_processing_p50_ms": pooled_b["processing_ms"]["p50"] - pooled_a["processing_ms"]["p50"],
        "B_minus_A_processing_p95_ms": pooled_b["processing_ms"]["p95"] - pooled_a["processing_ms"]["p95"],
        "B_minus_A_processing_p99_ms": pooled_b["processing_ms"]["p99"] - pooled_a["processing_ms"]["p99"],
        "B_minus_A_cpu_mean_ms": pooled_b["cpu_ms"]["mean"] - pooled_a["cpu_ms"]["mean"],
        "B_minus_A_speckle_mean_ms": pooled_b["speckle_pair_ms"]["mean"] - pooled_a["speckle_pair_ms"]["mean"],
    }

    report = {
        "schema": "sgbm-v24-ai2-abba-block-v1",
        "campaign_id": args.campaign_id,
        "continuous_exclusive_gpu_lock": True,
        "block_wall_s": round(block_wall_s, 3),
        "device": args.device,
        "affinity": args.affinity,
        "warmup_per_leg": args.warmup,
        "frames_per_leg": args.frames,
        "profile": args.profile,
        "pooled_A": pooled_a,
        "pooled_B": pooled_b,
        "paired_delta_B_minus_A": delta,
        "legs": leg_summaries,
    }
    out_json = camp_dir / "abba_summary.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"[ABBA DONE] {args.campaign_id}: A({cand_a['label']})={pooled_a['processing_ms']['mean']:.3f}ms "
        f"vs B({cand_b['label']})={pooled_b['processing_ms']['mean']:.3f}ms "
        f"(delta={delta['B_minus_A_processing_mean_ms']:+.3f}ms, "
        f"cpu_delta={delta['B_minus_A_cpu_mean_ms']:+.3f}ms, "
        f"p99_delta={delta['B_minus_A_processing_p99_ms']:+.3f}ms)",
        flush=True,
    )


def _run_one_fixed_rate(
    folder: Path,
    cand: dict[str, Any],
    fps: float,
    warmup_inputs: int,
    measured_inputs: int,
    affinity: str,
    verify_golden_dir: Path | None = None,
) -> dict[str, Any]:
    prod_exe = (cm.BUILD_AI2 / "ai2_fixed_rate_benchmark").resolve()
    if not prod_exe.is_file():
        raise RuntimeError(f"Missing {prod_exe}; run build-all first")

    prod_out = folder / "producer"
    if cand["kind"] == "v24_gpu":
        env = cm.build_gpu_env(
            cand["device"],
            cand["variant"],
            profile=0,
            tile=cand["tile"],
            ring=cand["ring"],
            wg=cand["wg"],
            preset=cand["preset"],
        )
        backend = "gpu_stream"
    elif cand["kind"] == "opencv_cpu":
        env = {**cm.clean_env(), "SGBM_PROFILE": "0", "OPENBLAS_NUM_THREADS": "1"}
        backend = "opencv"
    else:
        raise ValueError(f"Unsupported fixed-rate candidate kind: {cand['kind']}")

    argv = [
        str(prod_exe),
        "--data",
        str(cm.DEFAULT_DATA_DIR),
        "--out-dir",
        str(prod_out),
        "--backend",
        backend,
        "--threads",
        str(cand["threads"]),
        "--fps",
        str(fps),
        "--warmup-inputs",
        str(warmup_inputs),
        "--measured-inputs",
        str(measured_inputs),
    ]
    if verify_golden_dir is not None:
        argv.extend(["--verify-golden-dir", str(verify_golden_dir.resolve())])
    cm.execute_monitored(folder, argv, env, affinity, allow_verify_resume=False)
    psumm = json.loads((prod_out / "producer_summary.json").read_text())
    meta = json.loads((folder / "metadata.json").read_text())
    tel = json.loads((folder / "telemetry.json").read_text())

    # Parse in-process steady smaps if dumped (using deduplicated workspace capacity!)
    steady_smaps_file = prod_out / "smaps_05_after_drain.txt"
    if steady_smaps_file.is_file():
        mm = psumm["measured_metrics"]
        v24_obs = meta.get("active_config_observed", {}).get("v24_active_config") or {}
        overlap_en = bool(v24_obs.get("overlap", 0) == 1)
        cov_ws, _ = cm.compute_covered_workspace_bytes(
            mm["cpu_workspace_bytes_max"],
            mm["speckle_workspace_bytes_max"],
            overlap_en,
        )
        known_ledger = {
            "replay_preload_raw_pixels": psumm["config"]["raw_preload_pixel_bytes"],
            "rectify_remap_luts_4x_float32": 4 * 816 * 608 * 4,
            "covered_unique_sgbm_and_speckle_workspace_capacity": cov_ws or 0,
        }
        smaps_bd = cm.parse_smaps_breakdown(steady_smaps_file.read_text(errors="replace"), known_ledger)
        (prod_out / "steady_smaps_breakdown.json").write_text(json.dumps(smaps_bd, indent=2) + "\n")
        psumm["steady_smaps_breakdown"] = smaps_bd

    psumm["external_telemetry"] = {
        "process_time": meta.get("process_time"),
        "sampled_max_pss_kib_not_exact_peak": tel.get("sampled_max_pss_kib_not_exact_peak"),
        "verified_pid_sample_count": tel.get("verified_pid_sample_count"),
        "host_cpu_busy_pct": meta.get("host_cpu_busy_pct"),
        "active_config_observed": meta.get("active_config_observed"),
    }
    (folder / "combined_fixed_rate_summary.json").write_text(json.dumps(psumm, indent=2) + "\n")
    return psumm


def cmd_run_fixed_rate(args: argparse.Namespace) -> None:
    """Run independent steady_clock producer exploration (e.g. 5/10/15/20 FPS) or paired ABBA."""
    out_root = Path(args.results_root).resolve()
    camp_dir = out_root / "campaigns" / args.campaign_id
    if camp_dir.exists():
        raise RuntimeError(f"Refusing to overwrite existing campaign: {camp_dir}")

    cands = [parse_candidate_spec(s, args.device) for s in args.specs]
    for c in cands:
        if c["device"] is not None:
            require_acceptance_gate(out_root, c["device"], c["tuple_key"])
        else:
            require_acceptance_gate(out_root, None, None)

    camp_dir.mkdir(parents=True, exist_ok=False)
    all_runs = []

    with cm.GLOBAL_LOCK:
        if args.abba:
            if len(cands) != 2 or len(args.fps_list) != 1:
                raise RuntimeError("--abba requires exactly 2 candidate specs and 1 --fps-list value")
            fps = args.fps_list[0]
            warmup_in = max(5, int(round(fps * args.warmup_seconds)))
            meas_in = max(20, int(round(fps * args.measured_seconds)))
            legs = [("A1", cands[0]), ("B1", cands[1]), ("B2", cands[1]), ("A2", cands[0])]
            for leg_id, c in legs:
                dev_tag = c["device"] if c["device"] else "CPU"
                rname = f"fixed-abba-{leg_id}-{dev_tag}-{c['label']}-fps{fps:g}"
                s = _run_one_fixed_rate(camp_dir / "runs" / rname, c, fps, warmup_in, meas_in, args.affinity)
                s["leg"] = leg_id
                s["label"] = c["label"]
                all_runs.append(s)
        else:
            for fps in args.fps_list:
                warmup_in = max(5, int(round(fps * args.warmup_seconds)))
                meas_in = max(20, int(round(fps * args.measured_seconds)))
                for idx, c in enumerate(cands):
                    dev_tag = c["device"] if c["device"] else "CPU"
                    rname = f"fixed-explore-{idx:02d}-{dev_tag}-{c['label']}-fps{fps:g}"
                    s = _run_one_fixed_rate(
                        camp_dir / "runs" / rname, c, fps, warmup_in, meas_in, args.affinity
                    )
                    s["label"] = c["label"]
                    all_runs.append(s)
                    ml = s["measured_ledger"]
                    mm = s["measured_metrics"]
                    age_p95 = mm["input_to_output_age_exposure_ms"]["p95"] if mm["input_to_output_age_exposure_ms"] else None
                    print(
                        f"[FIXED {fps:g}FPS] {c['label']}: supplied={ml['supplied']} "
                        f"overwritten={ml['overwritten_in_pending']} produced={ml['produced']} "
                        f"out_fps={mm['output_fps_over_completion_window']:.2f} age_p95={age_p95}",
                        flush=True,
                    )

    out_json = camp_dir / "fixed_rate_campaign_summary.json"
    out_json.write_text(
        json.dumps(
            {
                "campaign_id": args.campaign_id,
                "mode": "paired_abba" if args.abba else "exploration",
                "device": args.device,
                "affinity": args.affinity,
                "fps_list": args.fps_list,
                "note": "FPS levels are exploratory desktop stress probes, NOT RK3576 product pass/fail thresholds.",
                "runs": all_runs,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"[FIXED-RATE CAMPAIGN COMPLETE] {out_json}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-root", default=str(cm.OUT_DEFAULT))
    sub = ap.add_subparsers(dest="subcmd", required=True)

    p_b = sub.add_parser("build-all")
    p_b.add_argument("--jobs", type=int, default=4)
    p_b.add_argument("--include-v23-ref", action="store_true")
    p_b.set_defaults(func=cmd_build_all)

    p_vm = sub.add_parser("verify-matrix")
    p_vm.add_argument("--devices", nargs="+", choices=["RTX", "Intel"], default=["RTX", "Intel"])
    p_vm.add_argument("--affinity", default="0-11")
    p_vm.add_argument("--resume", action="store_true")
    p_vm.add_argument("--continue-other-devices", action="store_true")
    p_vm.set_defaults(func=cmd_verify_matrix)

    p_ve = sub.add_parser("verify-extra-configs")
    p_ve.add_argument("--device", required=True, choices=["RTX", "Intel"])
    p_ve.add_argument("--preset", default="J8", choices=["J8", "J5"])
    p_ve.add_argument("--tile", type=int, required=True)
    p_ve.add_argument("--ring", type=int, default=1, choices=[0, 1])
    p_ve.add_argument("--wg", type=int, default=16)
    p_ve.add_argument("--variants", nargs="+", choices=list(cm.VARIANTS), required=True)
    p_ve.add_argument("--affinity", default="0-11")
    p_ve.add_argument("--resume", action="store_true")
    p_ve.set_defaults(func=cmd_verify_extra_configs)

    p_v23 = sub.add_parser("verify-v23-crosscheck")
    p_v23.add_argument("--devices", nargs="+", choices=["RTX", "Intel"], default=["RTX", "Intel"])
    p_v23.add_argument("--affinity", default="0-11")
    p_v23.add_argument("--resume", action="store_true")
    p_v23.set_defaults(func=cmd_verify_v23_crosscheck)

    p_cert = sub.add_parser("certify-acceptance")
    p_cert.add_argument("--devices", nargs="+", choices=["RTX", "Intel"], default=["RTX", "Intel"])
    p_cert.add_argument("--ai1-safety-manifest", required=True)
    p_cert.add_argument("--host-diag-json", required=True)
    p_cert.set_defaults(func=cmd_certify_acceptance)

    p_scr = sub.add_parser("run-screen")
    p_scr.add_argument("--campaign-id", required=True)
    p_scr.add_argument("--device", default="RTX", choices=["RTX", "Intel"])
    p_scr.add_argument("--specs", nargs="+", required=True)
    p_scr.add_argument("--warmup", type=int, default=5)
    p_scr.add_argument("--frames", type=int, default=20)
    p_scr.add_argument("--profile", type=int, default=0, choices=[0, 1])
    p_scr.add_argument("--affinity", default="0-11")
    p_scr.set_defaults(func=cmd_run_screen)

    p_abba = sub.add_parser("run-abba")
    p_abba.add_argument("--campaign-id", required=True)
    p_abba.add_argument("--device", default="RTX", choices=["RTX", "Intel"])
    p_abba.add_argument("--spec-a", required=True)
    p_abba.add_argument("--spec-b", required=True)
    p_abba.add_argument("--warmup", type=int, default=5)
    p_abba.add_argument("--frames", type=int, default=70)
    p_abba.add_argument("--profile", type=int, default=0, choices=[0, 1])
    p_abba.add_argument("--allow-diagnostic-profile1", action="store_true")
    p_abba.add_argument("--affinity", default="0-11")
    p_abba.set_defaults(func=cmd_run_abba)

    p_fr = sub.add_parser("run-fixed-rate")
    p_fr.add_argument("--campaign-id", required=True)
    p_fr.add_argument("--device", default="RTX", choices=["RTX", "Intel"])
    p_fr.add_argument("--specs", nargs="+", required=True)
    p_fr.add_argument("--fps-list", nargs="+", type=float, default=[5.0, 10.0, 15.0, 20.0])
    p_fr.add_argument("--warmup-seconds", type=float, default=1.0)
    p_fr.add_argument("--measured-seconds", type=float, default=6.0)
    p_fr.add_argument("--abba", action="store_true")
    p_fr.add_argument("--affinity", default="0-11")
    p_fr.set_defaults(func=cmd_run_fixed_rate)

    return ap


def main() -> None:
    ap = build_parser()
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted by Ctrl-C; raw logs preserved.", file=sys.stderr, flush=True)
        raise SystemExit(130)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1)
