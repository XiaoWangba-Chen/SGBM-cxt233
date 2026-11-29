#!/usr/bin/env python3
"""Phase 6A (fresh campaign c02r1 + c03; completed c01 screen20 and partial c02 are preserved untouched):
1. Profile=0 (J8/T32/Ring1/WG16) 5+70 continuous-lock paired ABBA attribution on RTX and Intel:
   - V23_REF vs P0 (independent V2.3 3035646 binary vs V2.4 G P0)
   - P0 vs P1 (P1 - P0: Speckle opt alone)
   - P0 vs P2 (P2 - P0: CPU/GPU overlap alone)
   - P1 vs P3 (P3 - P1: adding overlap onto Speckle opt)
   - P2 vs P3 (P3 - P2: adding Speckle opt onto overlap)
   - P0 vs P3 (P3 - P0: direct joint gain vs baseline, never inferred by summing)
2. Separate Profile=1 Diagnostic Suite (excluded from production tables; actual_gpu_overlap_ms=null).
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

    pairs = [
        ("V23-vs-P0", "V23_REF:J8:T32:R1:WG16", "P0"),
        ("P0-vs-P1", "P0", "P1"),
        ("P0-vs-P2", "P0", "P2"),
        ("P1-vs-P3", "P1", "P3"),
        ("P2-vs-P3", "P2", "P3"),
        ("P0-vs-P3", "P0", "P3"),
    ]
    for dev in ("RTX", "Intel"):
        for tag, sa, sb in pairs:
            camp.cmd_run_abba(
                argparse.Namespace(
                    results_root=out_root,
                    campaign_id=f"c02r1-formal70-abba-{dev}-{tag}",
                    device=dev,
                    spec_a=sa,
                    spec_b=sb,
                    warmup=5,
                    frames=70,
                    profile=0,
                    allow_diagnostic_profile1=False,
                    affinity=aff,
                )
            )

    camp.cmd_run_screen(
        argparse.Namespace(
            results_root=out_root,
            campaign_id="c03-diag-prof1-RTX-70",
            device="RTX",
            specs=["P0", "P1", "P2", "P3"],
            warmup=5,
            frames=70,
            profile=1,
            affinity=aff,
        )
    )
    camp.cmd_run_screen(
        argparse.Namespace(
            results_root=out_root,
            campaign_id="c03-diag-prof1-Intel-20",
            device="Intel",
            specs=["P0", "P1", "P2", "P3"],
            warmup=5,
            frames=20,
            profile=1,
            affinity=aff,
        )
    )
    print("[PHASE 6A COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
