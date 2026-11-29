#!/usr/bin/env python3
"""Extract and print exact stage-by-stage tables from V2.3 JSON benchmark results."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "experiment-build/v2.3-results"


def f3(v):
    return f"{v:.3f}" if isinstance(v, (int, float)) else "null"


def dump_gpu_list(title, path):
    print(f"\n==================== {title} ====================")
    data = json.loads(path.read_text())
    for r in data:
        tl = r.get("timeline") or {}
        nv = ((r.get("telemetry") or {}).get("post") or {}).get("nvidia") or {}
        th = ((r.get("telemetry") or {}).get("post") or {}).get("thermal_c") or {}
        igpu = ((r.get("telemetry") or {}).get("post") or {}).get("intel_gt_cur_mhz")
        cpum = ((r.get("telemetry") or {}).get("post") or {}).get("cpu_mhz_mean")
        pm = r["processing_ms"]
        cm = r["cpu_ms"]
        ac = r["active_config"]
        print(
            f"{r['device']:5s} | {r['label']:42s} | T={r['tile']:2d} R={int(r['ring'])} P={int(r['profile_on'])} | "
            f"proc={pm['mean']:8.3f} (p50={pm['p50']:8.3f} p95={pm['p95']:8.3f} p99={pm['p99']:8.3f}) | "
            f"cpu={cm['mean']:7.3f} (p50={cm['p50']:7.3f} p95={cm['p95']:7.3f}) | "
            f"remap={r['remap_mean_ms']:5.3f} spkL={r['left_speckle_mean_ms']:5.3f} spkR={r['right_speckle_mean_ms']:5.3f} spk={r['speckle_mean_ms']:6.3f} "
            f"lr={r['lr_mean_ms']:5.3f} dep={r['depth_mean_ms']:5.3f} post={r['post_mean_ms']:5.3f} "
            f"enq={r['enqueue_ms']:6.3f} wait={r['wait_ms']:7.3f} | "
            f"h2d={f3(r['h2d_ms'])} feat={f3(r['feature_ms'])} bt={f3(r['bt_ms'])} btfuse={f3(r['bt_block_fused_ms'])} "
            f"bh={f3(r['box_h_ms'])} bv={f3(r['box_v_ms'])} p0={f3(r['path0_lr_ms'])} p1={f3(r['path1_rl_ms'])} "
            f"p2={f3(r['path2_ud_ms'])} wta={f3(r['wta_ms'])} d2h={f3(r['d2h_ms'])} dcopy={f3(r['device_copy_ms'])} | "
            f"ksum={f3(tl.get('kern_event_sum_ms'))} gspan={f3(tl.get('gpu_span_ms'))} ggap={f3(tl.get('gpu_gap_ms'))} | "
            f"bytes={r['device_bytes']} ({r['device_mib']:.3f}MiB) bts={int(ac['bt_scratch_allocated'])} fastq={int(ac['fast_queue_active'])} "
            f"fmode={ac['active_fmode']} wta_path={ac['wta_execution_path']} rss={r['peak_rss_mib']:.1f}MiB launches={int(r['launches'])} | "
            f"cpuMHz={cpum} iGPU={igpu} nv_clk={nv.get('gfx_mhz')}/{nv.get('mem_mhz')} nv_T={nv.get('temp_c')}C nv_P={nv.get('power_w')}/{nv.get('power_limit_w')}W nv_ps={nv.get('pstate')} th={th}"
        )


def dump_cpu_list(title, path):
    print(f"\n==================== {title} ====================")
    data = json.loads(path.read_text())
    for r in data:
        pm = r["processing_ms"]
        cm = r["cpu_ms"]
        cs = r.get("cpu_stages_ms") or {}
        print(
            f"{r['label']:42s} | thr={r['threads']} par={r['parallel_mode']} P={int(r['profile_on'])} | "
            f"proc={pm['mean']:7.3f} (p50={pm['p50']:7.3f} p95={pm['p95']:7.3f} p99={pm['p99']:7.3f}) | "
            f"cpu={cm['mean']:7.3f} (p50={cm['p50']:7.3f} p95={cm['p95']:7.3f}) | "
            f"remap={r['remap_mean_ms']:5.3f} L={r['left_mean_ms']:6.3f} R={r['right_mean_ms']:6.3f} pair={r['pair_mean_ms']:7.3f} "
            f"lr={r['lr_mean_ms']:5.3f} dep={r['depth_mean_ms']:5.3f} post={r['post_mean_ms']:5.3f} | "
            f"prep={f3(cs.get('prep_ms'))} bt={f3(cs.get('bt_ms'))} win={f3(cs.get('window_ms'))} "
            f"agg={f3(cs.get('aggregate_ms'))} sel={f3(cs.get('select_ms'))} spk={f3(cs.get('speckle_ms'))} | "
            f"rss={r['peak_rss_mib']:.1f}MiB lpos={r['left_positive_mean']:.1f} lrc={r['lr_candidates_mean']:.1f} "
            f"lrr={r['lr_rejected_mean']:.1f} matched={r['matched_mean']:.1f} valid={r['valid_mean']:.1f}"
        )


if __name__ == "__main__":
    dump_gpu_list("SCREEN 5+20", ROOT / "screen-20/screen_5plus20.json")
    dump_gpu_list("FORMAL 5+70", ROOT / "formal-70/formal_5plus70.json")
    dump_gpu_list("FINAL 50+525 ABAB", ROOT / "final-525-abab/final_50plus525_abab.json")
    dump_gpu_list("TILE T16/T32/T64", ROOT / "tile-screening/tile_t16_t32_t64_formal70.json")
    dump_cpu_list("OPENCV & CUSTOM CPU 5+70", ROOT / "opencv-comparison/opencv_cpu_comparison_5plus70.json")
