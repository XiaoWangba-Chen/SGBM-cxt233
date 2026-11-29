#!/usr/bin/env python3
"""Phase 6B-2:
1. RTX 50+525 Final ABBA: P3 T32 vs P3 T64 (exercising non-T32 final campaign support).
2. Intel 50+525 Final ABBA: P0 vs P3 (J8/T32/Ring1/WG16).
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

    for cid, dev, sa, sb in [
        ("c04-final525-abba-RTX-P3-T32-vs-T64", "RTX", "GPU:J8:T32:R1:WG16:P3", "GPU:J8:T64:R1:WG16:P3"),
        ("c04-final525-abba-Intel-P0-vs-P3", "Intel", "P0", "P3"),
    ]:
        camp.cmd_run_abba(
            argparse.Namespace(
                results_root=out_root,
                campaign_id=cid,
                device=dev,
                spec_a=sa,
                spec_b=sb,
                warmup=50,
                frames=525,
                profile=0,
                allow_diagnostic_profile1=False,
                affinity=aff,
            )
        )
    print("[PHASE 6B-2 COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
