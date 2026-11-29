#!/usr/bin/env python3
"""Phase 5.D + 5.E:
1. Run independent V2.3 (3035646) vs V2.4 (G) P0 70-frame golden & per-frame count cross-check on RTX and Intel.
2. Pre-verify supplemental config tuples (RTX J8 T64, RTX J8 T16, Intel J5 T32 including J5_GUARD_CHECK)
   against 140 golden files + active config assertions so no unverified config is ever benchmarked.
3. Automatically certify and emit GPU_ACCEPTANCE.json bound to commit G.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))
import ai2_common as cm
import ai2_campaign as camp


def main() -> None:
    out_root = str(cm.OUT_DEFAULT)
    git_id = cm.git_worktree_identity(cm.ROOT)
    diag_json = cm.OUT_DEFAULT / f"gpu-environment-check/host-gpu-G-{git_id['git_head'][:12]}.json"
    safety_json = cm.OUT_DEFAULT / "AI1_SAFETY_VERIFICATION.json"

    # 1. V2.3 (3035646) independent binary cross-check
    camp.cmd_verify_v23_crosscheck(
        argparse.Namespace(
            results_root=out_root,
            devices=["RTX", "Intel"],
            affinity="0-11",
            resume=True,
        )
    )

    # 2. Supplemental configurations golden + active-config verification
    for dev, preset, tile in [
        ("RTX", "J8", 64),
        ("RTX", "J8", 16),
        ("Intel", "J5", 32),
        ("Intel", "J8", 16),
    ]:
        camp.cmd_verify_extra_configs(
            argparse.Namespace(
                results_root=out_root,
                device=dev,
                preset=preset,
                tile=tile,
                ring=1,
                wg=16,
                variants=["P0", "P1", "P2", "P3"],
                affinity="0-11",
                resume=True,
            )
        )

    # 3. Automated full GPU acceptance certification
    camp.cmd_certify_acceptance(
        argparse.Namespace(
            results_root=out_root,
            devices=["RTX", "Intel"],
            ai1_safety_manifest=str(safety_json),
            host_diag_json=str(diag_json),
        )
    )


if __name__ == "__main__":
    main()
