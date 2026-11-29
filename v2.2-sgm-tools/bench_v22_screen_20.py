#!/usr/bin/env python3
"""V2.2 Locked 5+20 Short Screening Suite across Experiments A, B, C, and D (RTX 4060 & Intel UHD).
Deduplicates identical (device, tile, profile_on, env) configurations across experiments while preserving full records.
"""
import copy
import json
from v22_common import (
    CAND_A_V21,
    CAND_B1,
    CAND_B_V21,
    CAND_C_V21,
    OUT_ROOT,
    run_gpu_benchmark,
)

SCREEN_DIR = OUT_ROOT / "screen-5plus20"
RUN_CACHE = {}


def cached_bench(dev, label, cfg, tile=32, prof=True, tl=True, keep_kernels=False, sub="shared"):
    key = (dev, tile, prof, tuple(sorted((k, str(v)) for k, v in cfg.items())))
    if key in RUN_CACHE and (not keep_kernels or RUN_CACHE[key].get("kernels")):
        rec = copy.deepcopy(RUN_CACHE[key])
        rec["label"] = label
        rec["reused_from_cache"] = True
        return rec
    rec = run_gpu_benchmark(
        dev, label, cfg, tile=tile, frames=20, warmup=5,
        profile_on=prof, timeline_trace=(tl and prof),
        keep_kernels=keep_kernels, save_raw_dir=SCREEN_DIR / sub,
    )
    RUN_CACHE[key] = copy.deepcopy(rec)
    return rec


def run_exp_a_fusion():
    """Experiment A: A0 vs A1 vs A2 vs A3 across Candidates A, B, C (T=32, 5+20 frames)."""
    cand_a = {**CAND_A_V21, "SGBM_SGM_COALESCED_SUB8": 1, "SGBM_SGM_HOST_OPT": 1}
    cand_b = {**CAND_B_V21, "SGBM_SGM_HOST_OPT": 1}
    cand_c = {**CAND_C_V21, "SGBM_SGM_COALESCED_SUB8": 1, "SGBM_SGM_HOST_OPT": 1}

    cases = [
        ("A0-OrigB1", CAND_B1),
        ("A0-CandA-Unfused", {**cand_a, "SGBM_SGM_FUSE_WTA": 0}),
        ("A1-CandA-FullFuse", {**cand_a, "SGBM_SGM_FUSE_WTA": 1}),
        ("A2-CandA-GrpSlim", {**cand_a, "SGBM_SGM_FUSE_WTA": 2}),
        ("A3-CandA-Hybrid", {**cand_a, "SGBM_SGM_FUSE_WTA": 3}),
        ("A0-CandB-Unfused", {**cand_b, "SGBM_SGM_FUSE_WTA": 0}),
        ("A1-CandB-FullFuse", {**cand_b, "SGBM_SGM_FUSE_WTA": 1}),
        ("A2-CandB-GrpSlim", {**cand_b, "SGBM_SGM_FUSE_WTA": 2}),
        ("A3-CandB-Hybrid", {**cand_b, "SGBM_SGM_FUSE_WTA": 3}),
        ("A0-CandC-Unfused", {**cand_c, "SGBM_SGM_FUSE_WTA": 0}),
        ("A1-CandC-FullFuse", {**cand_c, "SGBM_SGM_FUSE_WTA": 1}),
        ("A2-CandC-GrpSlim", {**cand_c, "SGBM_SGM_FUSE_WTA": 2}),
        ("A3-CandC-Hybrid", {**cand_c, "SGBM_SGM_FUSE_WTA": 3}),
    ]
    out = []
    for dev in ["RTX", "Intel"]:
        for i, (label, cfg) in enumerate(cases):
            rec = cached_bench(dev, label, cfg, tile=32, prof=True, tl=True, keep_kernels=(i == 0), sub="expA")
            print(
                f"[ExpA 5+20 {dev:5s}] {label:20s} | proc={rec['processing_ms']['mean']:7.2f} (p50={rec['processing_ms']['p50']:7.2f}) "
                f"cpu={rec['cpu_ms']['mean']:6.2f} SGM+WTA={rec['sgm_plus_wta_ms']:6.2f} (V={rec['path2_ud_ms']:5.2f} WTA={rec['wta_ms']:5.2f})",
                flush=True,
            )
            out.append(rec)
    return out


def run_exp_b_memory():
    """Experiment B: Coalesced SUB8, Prefetch/Lookahead, Transpose Cost negative test, Fusion traffic cut (5+20)."""
    cases = [
        ("ExpB-CandA-V21Base", {**CAND_A_V21, "SGBM_SGM_HOST_OPT": 1, "SGBM_SGM_FUSE_WTA": 0}),
        ("ExpB-CandA-Coal1", {**CAND_A_V21, "SGBM_SGM_COALESCED_SUB8": 1, "SGBM_SGM_HOST_OPT": 1, "SGBM_SGM_FUSE_WTA": 0}),
        ("ExpB-CandA-Coal2", {**CAND_A_V21, "SGBM_SGM_COALESCED_SUB8": 2, "SGBM_SGM_HOST_OPT": 1, "SGBM_SGM_FUSE_WTA": 0}),
        ("ExpB-CandA-TransposeC", {**CAND_A_V21, "SGBM_SGM_COALESCED_SUB8": 1, "SGBM_SGM_EXP_TRANSPOSE_C": 1, "SGBM_SGM_HOST_OPT": 1, "SGBM_SGM_FUSE_WTA": 0}),
        ("ExpB-CandC-V21Base", {**CAND_C_V21, "SGBM_SGM_HOST_OPT": 1, "SGBM_SGM_FUSE_WTA": 0}),
        ("ExpB-CandC-Coal1", {**CAND_C_V21, "SGBM_SGM_COALESCED_SUB8": 1, "SGBM_SGM_HOST_OPT": 1, "SGBM_SGM_FUSE_WTA": 0}),
        ("ExpB-CandC-Coal1-PF1", {**CAND_C_V21, "SGBM_SGM_COALESCED_SUB8": 1, "SGBM_SGM_PREFETCH_C": 1, "SGBM_SGM_HOST_OPT": 1, "SGBM_SGM_FUSE_WTA": 0}),
        ("ExpB-CandC-Coal1-PF2", {**CAND_C_V21, "SGBM_SGM_COALESCED_SUB8": 1, "SGBM_SGM_PREFETCH_C": 2, "SGBM_SGM_HOST_OPT": 1, "SGBM_SGM_FUSE_WTA": 0}),
        ("ExpB-CandC-Coal1-A1Fuse", {**CAND_C_V21, "SGBM_SGM_COALESCED_SUB8": 1, "SGBM_SGM_FUSE_WTA": 1, "SGBM_SGM_HOST_OPT": 1}),
    ]
    out = []
    for dev in ["RTX", "Intel"]:
        for label, cfg in cases:
            rec = cached_bench(dev, label, cfg, tile=32, prof=True, tl=True, sub="expB")
            print(
                f"[ExpB 5+20 {dev:5s}] {label:24s} | proc={rec['processing_ms']['mean']:7.2f} "
                f"SGM={rec['sgm_total_ms']:6.2f} (L/Bi={rec['path0_lr_ms']:5.2f} R={rec['path1_rl_ms']:5.2f} V={rec['path2_ud_ms']:5.2f}) "
                f"WTA={rec['wta_ms']:5.2f} MiB={rec['device_mib']:5.2f}",
                flush=True,
            )
            out.append(rec)
    return out


def run_exp_c_tiles():
    """Experiment C: T16, T32, T64, T128 across Candidates A, B, C (Unfused V2.1 vs V2.2 Fused, 5+20)."""
    configs = [
        ("V21-CandA", CAND_A_V21),
        ("V21-CandB", CAND_B_V21),
        ("V21-CandC", CAND_C_V21),
        ("V22-CandA-A1", {**CAND_A_V21, "SGBM_SGM_COALESCED_SUB8": 1, "SGBM_SGM_FUSE_WTA": 1, "SGBM_SGM_HOST_OPT": 1}),
        ("V22-CandB-A1", {**CAND_B_V21, "SGBM_SGM_FUSE_WTA": 1, "SGBM_SGM_HOST_OPT": 1}),
        ("V22-CandC-A1", {**CAND_C_V21, "SGBM_SGM_COALESCED_SUB8": 1, "SGBM_SGM_FUSE_WTA": 1, "SGBM_SGM_HOST_OPT": 1}),
    ]
    out = []
    for dev in ["RTX", "Intel"]:
        for tile in [16, 32, 64, 128]:
            for cname, cfg in configs:
                label = f"{cname}-T{tile}"
                rec = cached_bench(dev, label, cfg, tile=tile, prof=True, tl=True, sub="expC")
                print(
                    f"[ExpC 5+20 {dev:5s} T={tile:3d}] {cname:14s} | proc={rec['processing_ms']['mean']:7.2f} (p95={rec['processing_ms']['p95']:7.2f}) "
                    f"cpu={rec['cpu_ms']['mean']:6.2f} SGM+WTA={rec['sgm_plus_wta_ms']:6.2f} MiB={rec['device_mib']:5.2f} lch={rec['launches']:3.0f}",
                    flush=True,
                )
                out.append(rec)
    return out


def run_exp_d_host_schedule():
    """Experiment D: Host scheduling, Event sum vs GPU timeline span vs Wall-clock processing_ms (5+20)."""
    cand_c_a1 = {**CAND_C_V21, "SGBM_SGM_COALESCED_SUB8": 1, "SGBM_SGM_FUSE_WTA": 1}
    cases = [
        ("V20-B1-T32-Prof1", 32, True, CAND_B1),
        ("V21-CandA-T32-Host0-Prof1", 32, True, CAND_A_V21),
        ("V21-CandA-T32-Host1-Prof1", 32, True, {**CAND_A_V21, "SGBM_SGM_HOST_OPT": 1}),
        ("V22-CandC-A1-T32-Host0-Prof1", 32, True, {**cand_c_a1, "SGBM_SGM_HOST_OPT": 0}),
        ("V22-CandC-A1-T32-Host1-Prof1", 32, True, {**cand_c_a1, "SGBM_SGM_HOST_OPT": 1}),
        ("V22-CandC-A1-T32-Host0-Prof0", 32, False, {**cand_c_a1, "SGBM_SGM_HOST_OPT": 0}),
        ("V22-CandC-A1-T32-Host1-Prof0", 32, False, {**cand_c_a1, "SGBM_SGM_HOST_OPT": 1}),
        ("V22-CandC-A1-T64-Host0-Prof1", 64, True, {**cand_c_a1, "SGBM_SGM_HOST_OPT": 0}),
        ("V22-CandC-A1-T64-Host1-Prof1", 64, True, {**cand_c_a1, "SGBM_SGM_HOST_OPT": 1}),
        ("V22-CandC-A1-T64-Host0-Prof0", 64, False, {**cand_c_a1, "SGBM_SGM_HOST_OPT": 0}),
        ("V22-CandC-A1-T64-Host1-Prof0", 64, False, {**cand_c_a1, "SGBM_SGM_HOST_OPT": 1}),
    ]
    out = []
    for dev in ["RTX", "Intel"]:
        for label, tile, prof, cfg in cases:
            rec = cached_bench(dev, label, cfg, tile=tile, prof=prof, tl=prof, sub="expD")
            tl_info = rec.get("timeline", {})
            tl_str = (
                f"evSum={tl_info.get('all_event_sum_ms', 0):6.2f} gpuSpan={tl_info.get('gpu_span_ms', 0):6.2f} gap={tl_info.get('gpu_gap_ms', 0):5.2f}"
                if tl_info else "fast_queue(no_events)"
            )
            print(
                f"[ExpD 5+20 {dev:5s}] {label:28s} | proc={rec['processing_ms']['mean']:7.2f} cpu={rec['cpu_ms']['mean']:6.2f} "
                f"enq={rec['enqueue_ms']:6.2f} | {tl_str}",
                flush=True,
            )
            out.append(rec)
    return out


def main():
    SCREEN_DIR.mkdir(parents=True, exist_ok=True)
    exp_a = run_exp_a_fusion()
    (SCREEN_DIR / "exp_a_fusion_20.json").write_text(json.dumps(exp_a, indent=2))
    exp_b = run_exp_b_memory()
    (SCREEN_DIR / "exp_b_memory_20.json").write_text(json.dumps(exp_b, indent=2))
    exp_c = run_exp_c_tiles()
    (SCREEN_DIR / "exp_c_tiles_20.json").write_text(json.dumps(exp_c, indent=2))
    exp_d = run_exp_d_host_schedule()
    (SCREEN_DIR / "exp_d_schedule_20.json").write_text(json.dumps(exp_d, indent=2))
    print("ALL 5+20 SHORT SCREENING EXPERIMENTS (A, B, C, D) COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
