#!/usr/bin/env python3
"""Phase 6B-1:
1. RTX 50+525 Final ABBA blocks for worthwhile candidates P1 and P3 (vs P0).
2. RTX targeted supplemental 5+70 ABBA:
   - P3 T32 vs T64
   - T64 P0 vs P3
   - P3 T32 vs T16 (low-memory 14.470 MiB tier)
3. Intel targeted supplemental 5+70 ABBA:
   - P3 J8 vs J5 (verifying CPU core-time advantage under already-verified fmode=2 + scratch guard)
   - P3 J8 T32 vs T16 (low-memory + low-CPU tier)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))
import ai2_common as cm
import ai2_campaign as camp


def main() -> None:
    out_root = str(cm.OUT_DEFAULT)
    aff = "0-11"

    jobs = [
        # RTX 50+525 final ABBA
        ("c04-final525-abba-RTX-P0-vs-P1", "RTX", "P0", "P1", 50, 525),
        ("c04-final525-abba-RTX-P0-vs-P3", "RTX", "P0", "P3", 50, 525),
        # RTX supplemental 5+70 ABBA
        ("c05-supp70-abba-RTX-P3-T32-vs-T64", "RTX", "GPU:J8:T32:R1:WG16:P3", "GPU:J8:T64:R1:WG16:P3", 5, 70),
        ("c05-supp70-abba-RTX-T64-P0-vs-P3", "RTX", "GPU:J8:T64:R1:WG16:P0", "GPU:J8:T64:R1:WG16:P3", 5, 70),
        ("c05-supp70-abba-RTX-P3-T32-vs-T16", "RTX", "GPU:J8:T32:R1:WG16:P3", "GPU:J8:T16:R1:WG16:P3", 5, 70),
        # Intel supplemental 5+70 ABBA
        ("c05-supp70-abba-Intel-P3-J8-vs-J5", "Intel", "GPU:J8:T32:R1:WG16:P3", "GPU:J5:T32:R1:WG16:P3", 5, 70),
        ("c05-supp70-abba-Intel-P3-T32-vs-T16", "Intel", "GPU:J8:T32:R1:WG16:P3", "GPU:J8:T16:R1:WG16:P3", 5, 70),
    ]

    for cid, dev, sa, sb, wu, fr in jobs:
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
    print("[PHASE 6B-1 COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
