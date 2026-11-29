#!/usr/bin/env python3
"""Local-only V2.4 correctness matrix and gated P0/P1/P2/P3 runner.
Upgraded for AI2 acceptance:
- Resolves all paths from current worktree and logs resolved executable path + SHA256.
- Enforces exact 140-file golden filename + SHA256 invariance (read-only golden dir, zero auto-generation).
- Separates GPU_VERIFY_MATRIX.json from automated full GPU_ACCEPTANCE.json, and enforces accepted config scope.
- Supports independent --campaign-id (refusing overwrites), arbitrary --tile/--ring/--preset (final not hardcoded to T32).
- Uses continuous-lock paired ABBA blocks for formal (5+70) and final (50+525).
- Verifies benchmark PID via /proc/<pid>/exe before attributing smaps/PSS/status.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "v2.4-ai2-tools"))
import ai2_common as cm
import ai2_campaign as camp


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=["verify", "screen", "formal", "final", "tiles", "paced"])
    ap.add_argument("--results-root", default=str(cm.OUT_DEFAULT))
    ap.add_argument("--campaign-id", default=None, help="Required for performance phases; never overwrites")
    ap.add_argument("--devices", nargs="+", choices=["RTX", "Intel"], default=["RTX", "Intel"])
    ap.add_argument("--affinity", required=True, help="Explicit CPU set kept constant across all runs")
    ap.add_argument("--candidates", nargs="+", choices=list(cm.VARIANTS), default=["P1", "P2", "P3"])
    ap.add_argument("--baseline", choices=list(cm.VARIANTS), default="P0")
    ap.add_argument("--preset", choices=["J8", "J5"], default="J8")
    ap.add_argument("--tile", type=int, default=32)
    ap.add_argument("--ring", type=int, choices=[0, 1], default=1)
    ap.add_argument("--wg", type=int, default=16)
    ap.add_argument("--tiles-list", nargs="+", type=int, default=[16, 32, 64])
    ap.add_argument("--resume", action="store_true", help="Verify phase only")
    args = ap.parse_args()

    if args.resume and args.phase != "verify":
        ap.error("--resume is restricted to verify; formal performance runs must never stitch partial runs.")

    out_root = Path(args.results_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    if args.phase == "verify":
        ns = argparse.Namespace(
            results_root=str(out_root),
            devices=args.devices,
            affinity=args.affinity,
            resume=args.resume,
            continue_other_devices=False,
        )
        camp.cmd_verify_matrix(ns)
        return

    if not args.campaign_id:
        ap.error(f"--campaign-id is required for performance phase '{args.phase}' (refuses overwrites).")

    if args.phase == "screen":
        for dev in args.devices:
            specs = [
                f"GPU:{args.preset}:T{args.tile}:R{args.ring}:WG{args.wg}:{v}"
                for v in cm.VARIANTS
            ]
            ns = argparse.Namespace(
                results_root=str(out_root),
                campaign_id=f"{args.campaign_id}-{dev}-screen",
                device=dev,
                specs=specs,
                warmup=5,
                frames=20,
                profile=0,
                affinity=args.affinity,
            )
            camp.cmd_run_screen(ns)
        return

    if args.phase in ("formal", "final"):
        warmup, frames = (5, 70) if args.phase == "formal" else (50, 525)
        for dev in args.devices:
            spec_a = f"GPU:{args.preset}:T{args.tile}:R{args.ring}:WG{args.wg}:{args.baseline}"
            for cand_v in args.candidates:
                if cand_v == args.baseline:
                    continue
                spec_b = f"GPU:{args.preset}:T{args.tile}:R{args.ring}:WG{args.wg}:{cand_v}"
                ns = argparse.Namespace(
                    results_root=str(out_root),
                    campaign_id=f"{args.campaign_id}-{dev}-{args.phase}-{args.baseline}-vs-{cand_v}-T{args.tile}-R{args.ring}",
                    device=dev,
                    spec_a=spec_a,
                    spec_b=spec_b,
                    warmup=warmup,
                    frames=frames,
                    profile=0,
                    allow_diagnostic_profile1=False,
                    affinity=args.affinity,
                )
                camp.cmd_run_abba(ns)
        return

    if args.phase == "tiles":
        # Paired ABBA comparing base tile (--tile, e.g. T32) vs each other tile in --tiles-list
        for dev in args.devices:
            for cand_v in args.candidates:
                spec_a = f"GPU:{args.preset}:T{args.tile}:R{args.ring}:WG{args.wg}:{cand_v}"
                for t_other in args.tiles_list:
                    if t_other == args.tile:
                        continue
                    spec_b = f"GPU:{args.preset}:T{t_other}:R{args.ring}:WG{args.wg}:{cand_v}"
                    ns = argparse.Namespace(
                        results_root=str(out_root),
                        campaign_id=f"{args.campaign_id}-{dev}-tile-{cand_v}-T{args.tile}-vs-T{t_other}",
                        device=dev,
                        spec_a=spec_a,
                        spec_b=spec_b,
                        warmup=5,
                        frames=70,
                        profile=0,
                        allow_diagnostic_profile1=False,
                        affinity=args.affinity,
                    )
                    camp.cmd_run_abba(ns)
        return

    if args.phase == "paced":
        # Preserved ONLY as legacy serial-paced diagnostic; NOT asynchronous fixed-rate acceptance!
        camp_dir = out_root / "campaigns" / f"{args.campaign_id}-serial-paced-diagnostic"
        if camp_dir.exists():
            raise RuntimeError(f"Refusing to overwrite {camp_dir}")
        for dev in args.devices:
            for cand_v in args.candidates:
                tkey = cm.config_tuple_key(dev, args.preset, args.tile, args.ring, args.wg, cand_v)
                camp.require_acceptance_gate(out_root, dev, tkey)
        camp_dir.mkdir(parents=True, exist_ok=False)
        exe = (cm.BUILD_V24 / "custom_benchmark").resolve()
        with cm.GLOBAL_LOCK:
            for dev in args.devices:
                for cand_v in args.candidates:
                    for fps in (5, 10, 15, 20):
                        env = cm.build_gpu_env(
                            dev, cand_v, profile=0, tile=args.tile, ring=args.ring, wg=args.wg, preset=args.preset
                        )
                        env["SGBM_FIXED_FPS"] = str(fps)
                        rname = f"serial-paced-diag-{dev}-{cand_v}-T{args.tile}-fps{fps}"
                        f = cm.execute_monitored(
                            camp_dir / "runs" / rname,
                            camp.benchmark_argv(exe, cm.DEFAULT_DATA_DIR, 4, 5, 70),
                            env,
                            args.affinity,
                            allow_verify_resume=False,
                        )
                        s = cm.summarize_benchmark_run(f, expected_frames=None)
                        s["diagnostic_serial_paced_not_async_product_acceptance"] = True
                        (f / "summary.json").write_text(json.dumps(s, indent=2) + "\n")
                        print(f"[SERIAL-PACED-DIAG] {rname}: completed_rows={s['frames']}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped by Ctrl-C; attempt logs preserved.", file=sys.stderr, flush=True)
        raise SystemExit(130)
    except subprocess.TimeoutExpired as exc:
        print(f"TIMEOUT: {exc}; logs preserved.", file=sys.stderr, flush=True)
        raise SystemExit(124)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1)
