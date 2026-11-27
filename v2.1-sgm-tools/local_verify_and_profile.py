#!/usr/bin/env python3
"""Local OpenCL C 1.2 exhaustive correctness & comparative event profiler (Intel UHD unified-mem + RTX 4060).
Does NOT connect to RK3576 and never labels local host timings as RK3576 board measurements.
"""
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parent.parent
BUILD_GPU = ROOT / "experiment-build/host-gpu"
BUILD_FAST = ROOT / "experiment-build/host-fast-verify"
OUT_DIR = ROOT / "experiment-build/local-results-v2.1"
DATA_DIR = Path("/home/cxt/SB/zjl_uav/sgbm-benchmark-v2.0/next-20261123/data-hover35")
NV_CACHE = Path("/tmp/ai2-nv-cache")
NV_CACHE.mkdir(parents=True, exist_ok=True)
os.environ["CUDA_CACHE_PATH"] = str(NV_CACHE)
os.environ["CUDA_CACHE_MAXSIZE"] = "268435456"


def stats(vals):
    s = sorted(vals)
    def q(p):
        f = (len(s) - 1) * p
        lo = int(f)
        hi = min(lo + 1, len(s) - 1)
        return s[lo] + (s[hi] - s[lo]) * (f - lo)
    return {
        "mean": sum(s) / len(s),
        "median": q(0.5),
        "p95": q(0.95),
        "p99": q(0.99),
        "min": s[0],
        "max": s[-1],
    }


def parse_kernel_info(stderr_txt: str):
    info = {}
    for m in re.finditer(r"OpenCL kernel=(\S+) max_wg=(\d+) local_mem=(\d+) private_mem=(\d+) preferred_multiple=(\S+)", stderr_txt):
        info[m.group(1)] = {
            "max_wg": int(m.group(2)),
            "local_mem": int(m.group(3)),
            "private_mem": int(m.group(4)),
            "preferred_multiple": m.group(5),
        }
    return info


def run_sgm_correctness(dev: str, label: str, extra_env: dict, hover35: bool = False):
    env = {**os.environ, "SGBM_CL_DEVICE": dev, **{k: str(v) for k, v in extra_env.items()}}
    cmd = [str(BUILD_FAST / "sgm_correctness")]
    if hover35:
        cmd.append(str(DATA_DIR))
    t0 = time.monotonic()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    dt = time.monotonic() - t0
    (OUT_DIR / f"corr-{dev}-{label}.stdout").write_text(p.stdout)
    (OUT_DIR / f"corr-{dev}-{label}.stderr").write_text(p.stderr)
    if p.returncode != 0:
        raise RuntimeError(f"sgm_correctness failed dev={dev} label={label}: {p.stderr[-500:]}")
    last = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
    print(f"[CORRECTNESS] dev={dev:5s} {label:34s} {dt:5.2f}s -> {last}", flush=True)
    return {"device": dev, "label": label, "env": extra_env, "hover35": hover35, "wall_s": dt, "result": last,
            "kernels": parse_kernel_info(p.stderr)}


def run_bench(dev: str, label: str, extra_env: dict, frames: int = 20, warmup: int = 5, tile: int = 32, q4_dir=None, binary=None):
    env = {
        **os.environ,
        "SGBM_CL_DEVICE": dev,
        "SGBM_PROFILE": "1",
        "SGBM_STREAM_TILE": str(tile),
        "SGBM_CL_WG": "16",
        "SGBM_CL_LAYOUT": "4",
        "SGBM_STREAM_RING": "0",
        "OPENBLAS_NUM_THREADS": "1",
        **{k: str(v) for k, v in extra_env.items()},
    }
    if q4_dir is not None:
        env["SGBM_Q4_DIR"] = str(q4_dir)
    exe = binary or (BUILD_GPU / "custom_benchmark")
    cmd = [str(exe), str(DATA_DIR), "4", "1", str(warmup), str(frames), "128", "gpu_stream", "3", "0"]
    t0 = time.monotonic()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    dt = time.monotonic() - t0
    (OUT_DIR / f"bench-{dev}-{label}.csv").write_text(p.stdout)
    (OUT_DIR / f"bench-{dev}-{label}.log").write_text(p.stderr)
    if p.returncode != 0:
        raise RuntimeError(f"custom_benchmark failed dev={dev} label={label} rc={p.returncode}: {p.stderr[-500:]}")
    lines = p.stdout.splitlines()
    hdr = next(i for i, x in enumerate(lines) if x.startswith("frame,processing_ms,"))
    ncols = len(lines[hdr].split(","))
    rows = list(csv.DictReader([lines[hdr]] + [x for x in lines[hdr + 1:] if x.split(",")[0].isdigit() and len(x.split(",")) == ncols]))
    metrics = {k: stats([float(r[k]) for r in rows]) for k in rows[0] if k != "frame"}
    p0 = metrics["left_path0"]["mean"] + metrics["right_path0"]["mean"]
    p1 = metrics["left_path1"]["mean"] + metrics["right_path1"]["mean"]
    p2 = metrics["left_path2"]["mean"] + metrics["right_path2"]["mean"]
    summary = {
        "processing_mean_ms": metrics["processing_ms"]["mean"],
        "processing_p95_ms": metrics["processing_ms"]["p95"],
        "cpu_mean_ms": metrics["cpu_ms"]["mean"],
        "sgm_total_ms": p0 + p1 + p2,
        "path0_lr_ms": p0,
        "path1_rl_ms": p1,
        "path2_ud_ms": p2,
        "bt_ms": metrics["left_bt_gpu"]["mean"] + metrics["right_bt_gpu"]["mean"],
        "block_ms": metrics["left_block_gpu"]["mean"] + metrics["right_block_gpu"]["mean"],
        "wta_ms": metrics["left_wta_gpu"]["mean"] + metrics["right_wta_gpu"]["mean"],
        "enqueue_ms": metrics["left_enqueue"]["mean"] + metrics["right_enqueue"]["mean"],
        "wait_ms": metrics["left_wait"]["mean"] + metrics["right_wait"]["mean"],
        "launches": metrics["left_launches"]["mean"] + metrics["right_launches"]["mean"],
        "device_bytes": max(metrics["left_device_bytes"]["mean"], metrics["right_device_bytes"]["mean"]),
        "device_mib": max(metrics["left_device_bytes"]["mean"], metrics["right_device_bytes"]["mean"]) / (1024 ** 2),
    }
    print(f"[BENCH {dev:5s}] {label:32s} T={tile} N={frames} | SGM={summary['sgm_total_ms']:7.3f} "
          f"(L->R={p0:6.3f}, R->L={p1:6.3f}, U->D={p2:6.3f}) | proc={summary['processing_mean_ms']:7.3f} cpu={summary['cpu_mean_ms']:6.3f} buf={summary['device_mib']:.3f}MiB", flush=True)
    return {"device": dev, "label": label, "tile": tile, "frames": frames, "warmup": warmup, "env": extra_env, "wall_s": dt, "summary": summary,
            "kernels": parse_kernel_info(p.stderr)}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    q4_golden = OUT_DIR / "q4-golden-35"
    q4_golden.mkdir(exist_ok=True)
    for f in q4_golden.glob("*"):
        f.unlink()

    # 1. Generate CPU AVX2 golden 35-pair Q4 + LR + float32 3D depth
    print("Generating 35-pair CPU golden Q4/LR/depth...", flush=True)
    subprocess.run(
        [str(BUILD_GPU / "custom_benchmark"), str(DATA_DIR), "4", "1", "0", "35", "128", "avx2", "3", "0"],
        env={**os.environ, "SGBM_Q4_DIR": str(q4_golden), "OPENBLAS_NUM_THREADS": "1"},
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
    )

    corr_records = []
    # 2. Synthetic + D128 int16/int32 + Tile=1,3,5,32 + non-streaming correctness on Intel & RTX
    for dev in ["Intel", "RTX"]:
        for tag, env in [
            ("m0-base-stream5", {"SGBM_SGM_MODE": 0, "SGBM_SGM_WG": 16, "SGBM_CORRECTNESS_STREAMING": 1, "SGBM_STREAM_TILE": 5}),
            ("m1-red-wg8-stream3", {"SGBM_SGM_MODE": 1, "SGBM_SGM_WG": 8, "SGBM_CORRECTNESS_STREAMING": 1, "SGBM_STREAM_TILE": 3}),
            ("m1-red-wg32-full", {"SGBM_SGM_MODE": 1, "SGBM_SGM_WG": 32}),
            ("m2-b2-scalar-stream5", {"SGBM_SGM_MODE": 2, "SGBM_SGM_WG": 8, "SGBM_CORRECTNESS_STREAMING": 1, "SGBM_STREAM_TILE": 5}),
            ("m3-b3-vec-stream1", {"SGBM_SGM_MODE": 3, "SGBM_SGM_WG": 8, "SGBM_CORRECTNESS_STREAMING": 1, "SGBM_STREAM_TILE": 1}),
            ("m3-b3-vec-full", {"SGBM_SGM_MODE": 3, "SGBM_SGM_WG": 16}),
            ("m4-sub4-wg16-rmin-stream3", {"SGBM_SGM_MODE": 4, "SGBM_SGM_SUB_WG": 4, "SGBM_SGM_WG": 16, "SGBM_SGM_ROLLING_MIN": 1, "SGBM_CORRECTNESS_STREAMING": 1, "SGBM_STREAM_TILE": 3}),
            ("m4-sub8-wg16-rmin-stream5", {"SGBM_SGM_MODE": 4, "SGBM_SGM_SUB_WG": 8, "SGBM_SGM_WG": 16, "SGBM_SGM_ROLLING_MIN": 1, "SGBM_CORRECTNESS_STREAMING": 1, "SGBM_STREAM_TILE": 5}),
            ("m4-sub16-wg32-rmin-stream5", {"SGBM_SGM_MODE": 4, "SGBM_SGM_SUB_WG": 16, "SGBM_SGM_WG": 32, "SGBM_SGM_ROLLING_MIN": 1, "SGBM_CORRECTNESS_STREAMING": 1, "SGBM_STREAM_TILE": 5}),
            ("m4-sub32-wg32-rmin-stream5", {"SGBM_SGM_MODE": 4, "SGBM_SGM_SUB_WG": 32, "SGBM_SGM_WG": 32, "SGBM_SGM_ROLLING_MIN": 1, "SGBM_CORRECTNESS_STREAMING": 1, "SGBM_STREAM_TILE": 5}),
            ("bidir-wg32-vsub8-stream3", {"SGBM_SGM_BIDIR_H": 1, "SGBM_SGM_WG_H0": 32, "SGBM_SGM_MODE_V": 4, "SGBM_SGM_SUB_WG_V": 8, "SGBM_SGM_WG_V": 16, "SGBM_SGM_ROLLING_MIN": 1, "SGBM_CORRECTNESS_STREAMING": 1, "SGBM_STREAM_TILE": 3}),
            ("bidir-wg16-full", {"SGBM_SGM_BIDIR_H": 1, "SGBM_SGM_WG_H0": 16, "SGBM_SGM_MODE_V": 4, "SGBM_SGM_SUB_WG_V": 8, "SGBM_SGM_WG_V": 16}),
        ]:
            corr_records.append(run_sgm_correctness(dev, tag, env, hover35=False))

    # 3. Full 35-pair hover35 BOTH SIDES intermediate Lr (3 dirs) + minima + S + WTA + Q4 exact check
    corr_records.append(run_sgm_correctness(
        "RTX", "hover35-full-m4-sub8-wg16-rmin-t32",
        {"SGBM_SGM_MODE": 4, "SGBM_SGM_SUB_WG": 8, "SGBM_SGM_WG": 16, "SGBM_SGM_ROLLING_MIN": 1, "SGBM_CORRECTNESS_STREAMING": 1, "SGBM_STREAM_TILE": 32},
        hover35=True
    ))
    corr_records.append(run_sgm_correctness(
        "RTX", "hover35-full-bidir-wg32-vsub8-rmin-t32",
        {"SGBM_SGM_BIDIR_H": 1, "SGBM_SGM_WG_H0": 32, "SGBM_SGM_MODE_V": 4, "SGBM_SGM_SUB_WG_V": 8, "SGBM_SGM_WG_V": 16, "SGBM_SGM_ROLLING_MIN": 1, "SGBM_CORRECTNESS_STREAMING": 1, "SGBM_STREAM_TILE": 32},
        hover35=True
    ))
    corr_records.append(run_sgm_correctness(
        "Intel", "hover35-full-m4-sub8-wg16-rmin-t32",
        {"SGBM_SGM_MODE": 4, "SGBM_SGM_SUB_WG": 8, "SGBM_SGM_WG": 16, "SGBM_SGM_ROLLING_MIN": 1, "SGBM_CORRECTNESS_STREAMING": 1, "SGBM_STREAM_TILE": 32},
        hover35=True
    ))

    # 4. Full 35-pair end-to-end Q4 + LR + float32 depth golden check on Intel & RTX across key modes
    q4_checks = []
    for dev in ["Intel", "RTX"]:
        for tag, env in [
            ("q4-35-m1-wg16", {"SGBM_SGM_MODE": 1, "SGBM_SGM_WG": 16}),
            ("q4-35-m2-b2", {"SGBM_SGM_MODE": 2, "SGBM_SGM_WG": 16}),
            ("q4-35-m3-b3", {"SGBM_SGM_MODE": 3, "SGBM_SGM_WG": 16}),
            ("q4-35-m4-sub8-wg16-rmin", {"SGBM_SGM_MODE": 4, "SGBM_SGM_SUB_WG": 8, "SGBM_SGM_WG": 16, "SGBM_SGM_ROLLING_MIN": 1}),
            ("q4-35-bidir-wg32-vsub8-rmin", {"SGBM_SGM_BIDIR_H": 1, "SGBM_SGM_WG_H0": 32, "SGBM_SGM_MODE_V": 4, "SGBM_SGM_SUB_WG_V": 8, "SGBM_SGM_WG_V": 16, "SGBM_SGM_ROLLING_MIN": 1}),
            ("q4-35-perdir-hsub8-vwivec", {"SGBM_SGM_MODE_H0": 4, "SGBM_SGM_SUB_WG_H0": 8, "SGBM_SGM_WG_H0": 16, "SGBM_SGM_MODE_H1": 4, "SGBM_SGM_SUB_WG_H1": 8, "SGBM_SGM_WG_H1": 16, "SGBM_SGM_MODE_V": 3, "SGBM_SGM_WG_V": 16}),
        ]:
            q4_checks.append(run_bench(dev, tag, env, frames=35, warmup=0, tile=32, q4_dir=q4_golden))

    # 5. Comparative OpenCL Event Profiling Matrix (Experiments A, B, C, D, E) on Intel UHD (Unified Mem) & RTX 4060
    matrix = [
        ("B1-base-wg16", {"SGBM_SGM_MODE": 0, "SGBM_SGM_WG": 16}),
        ("ExpA-B1-wg4", {"SGBM_SGM_MODE": 0, "SGBM_SGM_WG": 4}),
        ("ExpA-B1-wg8", {"SGBM_SGM_MODE": 0, "SGBM_SGM_WG": 8}),
        ("ExpA-B1-wg32", {"SGBM_SGM_MODE": 0, "SGBM_SGM_WG": 32}),
        ("ExpA-B1-wg64", {"SGBM_SGM_MODE": 0, "SGBM_SGM_WG": 64}),
        ("ExpC-red-wg8", {"SGBM_SGM_MODE": 1, "SGBM_SGM_WG": 8}),
        ("ExpC-red-wg16", {"SGBM_SGM_MODE": 1, "SGBM_SGM_WG": 16}),
        ("ExpC-red-wg32", {"SGBM_SGM_MODE": 1, "SGBM_SGM_WG": 32}),
        ("ExpB-B2-scalar-wg16", {"SGBM_SGM_MODE": 2, "SGBM_SGM_WG": 16}),
        ("ExpB-B3-vec-wg8", {"SGBM_SGM_MODE": 3, "SGBM_SGM_WG": 8}),
        ("ExpB-B3-vec-wg16", {"SGBM_SGM_MODE": 3, "SGBM_SGM_WG": 16}),
        ("ExpAB4E-sub4-wg8", {"SGBM_SGM_MODE": 4, "SGBM_SGM_SUB_WG": 4, "SGBM_SGM_WG": 8}),
        ("ExpAB4E-sub4-wg16", {"SGBM_SGM_MODE": 4, "SGBM_SGM_SUB_WG": 4, "SGBM_SGM_WG": 16}),
        ("ExpAB4E-sub8-wg8", {"SGBM_SGM_MODE": 4, "SGBM_SGM_SUB_WG": 8, "SGBM_SGM_WG": 8}),
        ("ExpAB4E-sub8-wg16", {"SGBM_SGM_MODE": 4, "SGBM_SGM_SUB_WG": 8, "SGBM_SGM_WG": 16}),
        ("ExpAB4E-sub8-wg32", {"SGBM_SGM_MODE": 4, "SGBM_SGM_SUB_WG": 8, "SGBM_SGM_WG": 32}),
        ("ExpAB4E-sub16-wg16", {"SGBM_SGM_MODE": 4, "SGBM_SGM_SUB_WG": 16, "SGBM_SGM_WG": 16}),
        ("ExpAB4E-sub16-wg32", {"SGBM_SGM_MODE": 4, "SGBM_SGM_SUB_WG": 16, "SGBM_SGM_WG": 32}),
        ("ExpAB4E-sub32-wg32", {"SGBM_SGM_MODE": 4, "SGBM_SGM_SUB_WG": 32, "SGBM_SGM_WG": 32}),
        ("ExpE-sub8-wg16-rmin", {"SGBM_SGM_MODE": 4, "SGBM_SGM_SUB_WG": 8, "SGBM_SGM_WG": 16, "SGBM_SGM_ROLLING_MIN": 1}),
        ("ExpE-sub16-wg32-rmin", {"SGBM_SGM_MODE": 4, "SGBM_SGM_SUB_WG": 16, "SGBM_SGM_WG": 32, "SGBM_SGM_ROLLING_MIN": 1}),
        ("ExpD-Hsub8wg16-VwiVec", {"SGBM_SGM_MODE_H0": 4, "SGBM_SGM_SUB_WG_H0": 8, "SGBM_SGM_WG_H0": 16, "SGBM_SGM_MODE_H1": 4, "SGBM_SGM_SUB_WG_H1": 8, "SGBM_SGM_WG_H1": 16, "SGBM_SGM_MODE_V": 3, "SGBM_SGM_WG_V": 16}),
        ("ExpD-Hsub8wg32-Vsub8wg32-rmin", {"SGBM_SGM_MODE_H0": 4, "SGBM_SGM_SUB_WG_H0": 8, "SGBM_SGM_WG_H0": 32, "SGBM_SGM_MODE_H1": 4, "SGBM_SGM_SUB_WG_H1": 8, "SGBM_SGM_WG_H1": 32, "SGBM_SGM_MODE_V": 4, "SGBM_SGM_SUB_WG_V": 8, "SGBM_SGM_WG_V": 32, "SGBM_SGM_ROLLING_MIN": 1}),
        ("ExpDE-bidir-wg16-Vsub8-rmin", {"SGBM_SGM_BIDIR_H": 1, "SGBM_SGM_WG_H0": 16, "SGBM_SGM_MODE_V": 4, "SGBM_SGM_SUB_WG_V": 8, "SGBM_SGM_WG_V": 16, "SGBM_SGM_ROLLING_MIN": 1}),
        ("ExpDE-bidir-wg32-Vsub8-rmin", {"SGBM_SGM_BIDIR_H": 1, "SGBM_SGM_WG_H0": 32, "SGBM_SGM_MODE_V": 4, "SGBM_SGM_SUB_WG_V": 8, "SGBM_SGM_WG_V": 32, "SGBM_SGM_ROLLING_MIN": 1}),
    ]
    bench_records = []
    for dev in ["Intel", "RTX"]:
        for name, env in matrix:
            bench_records.append(run_bench(dev, name, env, frames=20, warmup=5, tile=32))
        # T64 comparison on baseline vs top candidates
        bench_records.append(run_bench(dev, "T64-B1-base-wg16", {"SGBM_SGM_MODE": 0, "SGBM_SGM_WG": 16}, frames=20, warmup=5, tile=64))
        bench_records.append(run_bench(dev, "T64-ExpE-sub8-wg16-rmin", {"SGBM_SGM_MODE": 4, "SGBM_SGM_SUB_WG": 8, "SGBM_SGM_WG": 16, "SGBM_SGM_ROLLING_MIN": 1}, frames=20, warmup=5, tile=64))
        # 70-frame formal interleaved A/B on T32
        bench_records.append(run_bench(dev, "Formal70-B1-base-t32-wg16", {"SGBM_SGM_MODE": 0, "SGBM_SGM_WG": 16}, frames=70, warmup=5, tile=32))
        bench_records.append(run_bench(dev, "Formal70-ExpE-sub8-wg16-rmin", {"SGBM_SGM_MODE": 4, "SGBM_SGM_SUB_WG": 8, "SGBM_SGM_WG": 16, "SGBM_SGM_ROLLING_MIN": 1}, frames=70, warmup=5, tile=32))
        bench_records.append(run_bench(dev, "Formal70-ExpDE-bidir-wg32-Vsub8-rmin", {"SGBM_SGM_BIDIR_H": 1, "SGBM_SGM_WG_H0": 32, "SGBM_SGM_MODE_V": 4, "SGBM_SGM_SUB_WG_V": 8, "SGBM_SGM_WG_V": 32, "SGBM_SGM_ROLLING_MIN": 1}, frames=70, warmup=5, tile=32))

    (OUT_DIR / "local-verification-and-profile.json").write_text(json.dumps({
        "correctness": corr_records,
        "q4_35_checks": q4_checks,
        "benchmarks": bench_records,
    }, indent=2))
    print("ALL LOCAL VERIFICATION AND PROFILING COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
