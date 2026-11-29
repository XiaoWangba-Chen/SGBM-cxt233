#!/usr/bin/env python3
"""Phase 7 & Phase 8:
1. OpenCV 3WAY 1T / 2T / 4T short screening (5+20) under identical pipeline & CPU affinity.
2. Select winning OpenCV thread count and run continuous-lock paired ABBA comparisons against
   final custom candidates (RTX P3 T32 5+70 & 50+525, RTX P3 T64 5+70, RTX P1 T32 5+70,
   Intel P3 J8 T32 5+70, Intel P3 J5 T32 5+70).
3. Run independent steady_clock fixed-rate producer 5 / 10 / 15 / 20 FPS exploration on
   RTX (P0, P1, P3 T32, P3 T64, OpenCV winner) and Intel (P0, P3 J8, P3 J5).
4. Run continuous-lock paired ABBA fixed-rate retests at discriminating FPS tiers:
   - RTX 20 FPS: P0 vs P3, P0 vs P1, OpenCV winner vs P3
   - RTX 15 FPS: P0 vs P3
   - Intel 10 FPS: P0 vs P3, P3 J8 vs P3 J5
   - Intel 5 FPS: P0 vs P3
5. Run one legacy serial-paced diagnostic (run_v24.py paced on RTX P3) strictly labeled as
   serial diagnostic to contrast against asynchronous producer semantics.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))
import ai2_common as cm
import ai2_campaign as camp


def main() -> None:
    out_root = str(cm.OUT_DEFAULT)
    aff = "0-11"

    # 1. OpenCV 3WAY 1/2/4T 5+20 screening
    ocv_screen_id = "c06-opencv-screen20-1T-2T-4T"
    camp.cmd_run_screen(
        argparse.Namespace(
            results_root=out_root,
            campaign_id=ocv_screen_id,
            device="RTX",
            specs=["OPENCV:1T", "OPENCV:2T", "OPENCV:4T"],
            warmup=5,
            frames=20,
            profile=0,
            affinity=aff,
        )
    )
    ocv_summary = json.loads(
        (cm.OUT_DEFAULT / "campaigns" / ocv_screen_id / "screen_summary.json").read_text()
    )
    best_ocv_run = min(ocv_summary["runs"], key=lambda r: r["processing_ms"]["mean"])
    best_ocv_spec = best_ocv_run["candidate_spec"]
    print(
        f"[OPENCV WINNER] {best_ocv_spec} mean={best_ocv_run['processing_ms']['mean']:.3f}ms "
        f"cpu={best_ocv_run['cpu_ms']['mean']:.3f}ms",
        flush=True,
    )

    # 2. Paired ABBA between OpenCV winner and final custom candidates
    ocv_abba_jobs = [
        ("c06-opencv-abba70-RTX-P3-T32", "RTX", best_ocv_spec, "P3", 5, 70),
        ("c06-opencv-abba70-RTX-P3-T64", "RTX", best_ocv_spec, "GPU:J8:T64:R1:WG16:P3", 5, 70),
        ("c06-opencv-abba70-RTX-P1-T32", "RTX", best_ocv_spec, "P1", 5, 70),
        ("c06-opencv-abba525-RTX-P3-T32", "RTX", best_ocv_spec, "P3", 50, 525),
        ("c06-opencv-abba70-Intel-P3-J8", "Intel", best_ocv_spec, "P3", 5, 70),
        ("c06-opencv-abba70-Intel-P3-J5", "Intel", best_ocv_spec, "GPU:J5:T32:R1:WG16:P3", 5, 70),
    ]
    for cid, dev, sa, sb, wu, fr in ocv_abba_jobs:
        camp.cmd_run_abba(
            argparse.Namespace(
                results_root=out_root,
                campaign_id=cid,
                device=dev,
                spec_a=sa,
                spec_b=sb,
                warmup=wu,
                frames=fr,
                profile=0,
                allow_diagnostic_profile1=False,
                affinity=aff,
            )
        )

    # 3. Independent steady_clock Fixed-Rate Producer 5/10/15/20 FPS Exploration
    camp.cmd_run_fixed_rate(
        argparse.Namespace(
            results_root=out_root,
            campaign_id="c07-fixed-explore-RTX-5-10-15-20fps",
            device="RTX",
            specs=["P0", "P1", "P3", "GPU:J8:T64:R1:WG16:P3", best_ocv_spec],
            fps_list=[5.0, 10.0, 15.0, 20.0],
            warmup_seconds=1.0,
            measured_seconds=6.0,
            abba=False,
            affinity=aff,
        )
    )
    camp.cmd_run_fixed_rate(
        argparse.Namespace(
            results_root=out_root,
            campaign_id="c07-fixed-explore-Intel-5-10-15-20fps",
            device="Intel",
            specs=["P0", "P3", "GPU:J5:T32:R1:WG16:P3"],
            fps_list=[5.0, 10.0, 15.0, 20.0],
            warmup_seconds=1.0,
            measured_seconds=6.0,
            abba=False,
            affinity=aff,
        )
    )

    # 4. Discriminating Fixed-Rate Paired ABBA Retests
    fixed_abba_jobs = [
        ("c08-fixed-abba-RTX-20fps-P0-vs-P3", "RTX", ["P0", "P3"], 20.0),
        ("c08-fixed-abba-RTX-20fps-P0-vs-P1", "RTX", ["P0", "P1"], 20.0),
        ("c08-fixed-abba-RTX-20fps-OpenCV-vs-P3", "RTX", [best_ocv_spec, "P3"], 20.0),
        ("c08-fixed-abba-RTX-15fps-P0-vs-P3", "RTX", ["P0", "P3"], 15.0),
        ("c08-fixed-abba-Intel-10fps-P0-vs-P3", "Intel", ["P0", "P3"], 10.0),
        ("c08-fixed-abba-Intel-10fps-J8-vs-J5", "Intel", ["P3", "GPU:J5:T32:R1:WG16:P3"], 10.0),
        ("c08-fixed-abba-Intel-5fps-P0-vs-P3", "Intel", ["P0", "P3"], 5.0),
    ]
    for cid, dev, sp_pair, fps in fixed_abba_jobs:
        camp.cmd_run_fixed_rate(
            argparse.Namespace(
                results_root=out_root,
                campaign_id=cid,
                device=dev,
                specs=sp_pair,
                fps_list=[fps],
                warmup_seconds=1.0,
                measured_seconds=8.0,
                abba=True,
                affinity=aff,
            )
        )

    # 5. Legacy serial-paced diagnostic reference (explicitly NOT async product acceptance)
    subprocess.run(
        [
            sys.executable,
            "-u",
            str(cm.ROOT / "v2.4-tools/run_v24.py"),
            "paced",
            "--results-root",
            out_root,
            "--campaign-id",
            "c09-legacy-serial-paced",
            "--devices",
            "RTX",
            "--candidates",
            "P0",
            "P3",
            "--affinity",
            aff,
        ],
        check=True,
    )
    print("[PHASE 7 & 8 COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
