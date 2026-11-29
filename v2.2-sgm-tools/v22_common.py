#!/usr/bin/env python3
"""Shared locked benchmark and correctness runner for AI2 V2.2 SGM-WTA Fusion."""
import csv
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parent.parent
BUILD_GPU = ROOT / "experiment-build/host-gpu"
BUILD_FAST = ROOT / "experiment-build/host-fast-verify"
OUT_ROOT = ROOT / "experiment-build/v2.2-results"
DATA_DIR = Path("/home/cxt/SB/zjl_uav/sgbm-benchmark-v2.0/next-20261123/data-hover35")
LOCAL_LOCK = Path("/tmp/sgbm-local-benchmark.lock")
NV_CACHE = Path("/tmp/ai2-v22-fusion-nv-cache")
NV_CACHE.mkdir(parents=True, exist_ok=True)
os.environ["CUDA_CACHE_PATH"] = str(NV_CACHE)
os.environ["CUDA_CACHE_MAXSIZE"] = "268435456"


def percentile(vals, q):
    if not vals:
        return 0.0
    s = sorted(vals)
    f = (len(s) - 1) * q
    lo = int(f)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (f - lo)


def stat_dict(vals):
    if not vals:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": sum(vals) / len(vals),
        "p50": percentile(vals, 0.50),
        "p95": percentile(vals, 0.95),
        "min": min(vals),
        "max": max(vals),
    }


def check_foreign_gpu_procs():
    """Verify no unlocked benchmark/correctness process is running once lock is acquired."""
    my_pid = os.getpid()
    bad = []
    try:
        out = subprocess.check_output(["ps", "-eo", "pid,comm,args"], text=True)
        for line in out.splitlines()[1:]:
            parts = line.strip().split(None, 2)
            if len(parts) < 3:
                continue
            pid = int(parts[0])
            if pid == my_pid:
                continue
            comm = parts[1]
            if comm in ("custom_benchmark", "sgbm_benchmark", "sgm_correctness", "opencl_sweep", "opencl_correctness", "wta_correctness"):
                bad.append({"pid": pid, "cmd": parts[2][:120]})
    except Exception:
        pass
    return bad


def run_locked_cmd(cmd, env, timeout=1800):
    """Acquire /tmp/sgbm-local-benchmark.lock exclusively and run command."""
    os.umask(0)
    LOCAL_LOCK.touch(exist_ok=True)
    try:
        LOCAL_LOCK.chmod(0o666)
    except OSError:
        pass
    t_wait0 = time.monotonic()
    with LOCAL_LOCK.open("a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        lock_wait_s = time.monotonic() - t_wait0
        # Wait briefly if any unlocked stray process is finishing
        stray = check_foreign_gpu_procs()
        retries = 0
        while stray and retries < 20:
            time.sleep(0.5)
            stray = check_foreign_gpu_procs()
            retries += 1
        t0 = time.monotonic()
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
        wall_s = time.monotonic() - t0
        fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    return p, wall_s, lock_wait_s, stray


def extract_kernel_info(stderr_text: str):
    info = {}
    for m in re.finditer(
        r"OpenCL kernel=(\S+) max_wg=(\d+) local_mem=(\d+) private_mem=(\d+) preferred_multiple=(\S+)",
        stderr_text,
    ):
        info[m.group(1)] = {
            "max_wg": int(m.group(2)),
            "local_mem": int(m.group(3)),
            "private_mem": int(m.group(4)),
            "preferred_multiple": m.group(5),
        }
    return info


def extract_timeline_trace(stderr_text: str, warmup: int):
    recs = []
    for m in re.finditer(
        r"timeline_trace launches=(\d+) kern_event_sum_ms=([0-9.eE+-]+) all_event_sum_ms=([0-9.eE+-]+) "
        r"kern_span_ms=([0-9.eE+-]+) gpu_span_ms=([0-9.eE+-]+) gpu_gap_ms=([0-9.eE+-]+)",
        stderr_text,
    ):
        recs.append({
            "launches": int(m.group(1)),
            "kern_event_sum_ms": float(m.group(2)),
            "all_event_sum_ms": float(m.group(3)),
            "kern_span_ms": float(m.group(4)),
            "gpu_span_ms": float(m.group(5)),
            "gpu_gap_ms": float(m.group(6)),
        })
    # Each stereo frame emits 2 profile() calls (left + right). Skip warmup*2.
    skip = warmup * 2
    if len(recs) <= skip:
        return {}
    measured = recs[skip:]
    n_pairs = len(measured) // 2
    if n_pairs == 0:
        return {}
    pair_kern_sum, pair_all_sum, pair_kern_span, pair_gpu_span, pair_gap = [], [], [], [], []
    for i in range(n_pairs):
        l, r = measured[2 * i], measured[2 * i + 1]
        pair_kern_sum.append(l["kern_event_sum_ms"] + r["kern_event_sum_ms"])
        pair_all_sum.append(l["all_event_sum_ms"] + r["all_event_sum_ms"])
        pair_kern_span.append(l["kern_span_ms"] + r["kern_span_ms"])
        pair_gpu_span.append(l["gpu_span_ms"] + r["gpu_span_ms"])
        pair_gap.append(l["gpu_gap_ms"] + r["gpu_gap_ms"])
    return {
        "kern_event_sum_ms": stat_dict(pair_kern_sum)["mean"],
        "all_event_sum_ms": stat_dict(pair_all_sum)["mean"],
        "kern_span_ms": stat_dict(pair_kern_span)["mean"],
        "gpu_span_ms": stat_dict(pair_gpu_span)["mean"],
        "gpu_gap_ms": stat_dict(pair_gap)["mean"],
        "gpu_span_p50_ms": stat_dict(pair_gpu_span)["p50"],
    }


def run_gpu_benchmark(
    device: str,
    label: str,
    sgm_env: dict,
    tile: int = 32,
    frames: int = 20,
    warmup: int = 5,
    profile_on: bool = True,
    timeline_trace: bool = False,
    keep_kernels: bool = False,
    save_raw_dir: Path = None,
):
    clean_env = {
        k: v for k, v in os.environ.items()
        if not k.startswith("SGBM_") and not k.startswith("AI1_")
    }
    env = {
        **clean_env,
        "SGBM_CL_DEVICE": device,
        "SGBM_STREAM_TILE": str(tile),
        "SGBM_CL_WG": "16",
        "SGBM_CL_LAYOUT": "4",
        "SGBM_STREAM_RING": "0",
        "OPENBLAS_NUM_THREADS": "1",
        **{k: str(v) for k, v in sgm_env.items()},
    }
    if profile_on:
        env["SGBM_PROFILE"] = "1"
    if timeline_trace and profile_on:
        env["SGBM_TIMELINE_TRACE"] = "1"

    cmd = [
        str(BUILD_GPU / "custom_benchmark"),
        str(DATA_DIR),
        "4",
        "1",
        str(warmup),
        str(frames),
        "128",
        "gpu_stream",
        "3",
        "0",
    ]
    p, wall_s, lock_wait_s, stray = run_locked_cmd(cmd, env, timeout=2400)
    if save_raw_dir is not None:
        save_raw_dir.mkdir(parents=True, exist_ok=True)
        (save_raw_dir / f"{device}-{label}.csv").write_text(p.stdout)
        (save_raw_dir / f"{device}-{label}.log").write_text(p.stderr)
    if p.returncode != 0:
        raise RuntimeError(f"Benchmark failed ({device} {label} T={tile}):\n{p.stderr[-800:]}")

    lines = p.stdout.splitlines()
    hdr = next(i for i, x in enumerate(lines) if x.startswith("frame,processing_ms,"))
    ncols = len(lines[hdr].split(","))
    rows = list(
        csv.DictReader(
            [lines[hdr]]
            + [x for x in lines[hdr + 1:] if x.split(",")[0].isdigit() and len(x.split(",")) == ncols]
        )
    )
    if len(rows) != frames:
        raise RuntimeError(f"Expected {frames} rows, got {len(rows)} for {device} {label}")

    col = lambda k: [float(r[k]) for r in rows]
    pair_series = lambda k: [float(r["left_" + k]) + float(r["right_" + k]) for r in rows]
    pair_mean = lambda k: sum(pair_series(k)) / len(rows)
    pair_p50 = lambda k: percentile(pair_series(k), 0.50)

    proc_st = stat_dict(col("processing_ms"))
    cpu_st = stat_dict(col("cpu_ms"))
    sub_st = stat_dict(col("submit_wait_ms"))

    rss_m = re.search(r"peak_rss_kib=(\d+)", p.stderr)
    peak_rss_mib = int(rss_m.group(1)) / 1024.0 if rss_m else 0.0

    p0 = pair_mean("path0") if profile_on else 0.0
    p1 = pair_mean("path1") if profile_on else 0.0
    p2 = pair_mean("path2") if profile_on else 0.0
    wta = pair_mean("wta_gpu") if profile_on else 0.0
    sgm = p0 + p1 + p2

    rec = {
        "device": device,
        "label": label,
        "tile": tile,
        "frames": frames,
        "warmup": warmup,
        "profile_on": profile_on,
        "env": sgm_env,
        "wall_s": wall_s,
        "lock_wait_s": lock_wait_s,
        "foreign_gpu_procs": stray,
        "processing_ms": proc_st,
        "cpu_ms": cpu_st,
        "submit_wait_ms": sub_st,
        "remap_mean_ms": sum(col("remap_ms")) / len(rows),
        "pair_mean_ms": sum(col("pair_ms")) / len(rows),
        "post_mean_ms": sum(col("post_ms")) / len(rows),
        "speckle_mean_ms": sum([float(r["left_speckle_ms"]) + float(r["right_speckle_ms"]) for r in rows]) / len(rows),
        "h2d_ms": pair_mean("h2d") if profile_on else 0.0,
        "feature_ms": pair_mean("feature_gpu") if profile_on else 0.0,
        "bt_ms": pair_mean("bt_gpu") if profile_on else 0.0,
        "box_h_ms": pair_mean("box_h") if profile_on else 0.0,
        "box_v_ms": pair_mean("box_v") if profile_on else 0.0,
        "block_ms": (pair_mean("box_h") + pair_mean("box_v")) if profile_on else 0.0,
        "path0_lr_ms": p0,
        "path1_rl_ms": p1,
        "path2_ud_ms": p2,
        "sgm_total_ms": sgm,
        "sgm_p50_ms": percentile([a + b + c for a, b, c in zip(pair_series("path0"), pair_series("path1"), pair_series("path2"))], 0.50) if profile_on else 0.0,
        "wta_ms": wta,
        "wta_p50_ms": pair_p50("wta_gpu") if profile_on else 0.0,
        "sgm_plus_wta_ms": sgm + wta,
        "d2h_ms": pair_mean("d2h") if profile_on else 0.0,
        "enqueue_ms": pair_mean("enqueue") if profile_on else 0.0,
        "wait_ms": pair_mean("wait") if profile_on else 0.0,
        "launches": pair_mean("launches") if profile_on else 0.0,
        "bt_rows": pair_mean("bt_rows") if profile_on else 0.0,
        "halo_repeat_rows": pair_mean("halo_repeat_rows") if profile_on else 0.0,
        "device_bytes": int(max(sum(col("left_device_bytes")) / len(rows), sum(col("right_device_bytes")) / len(rows))) if profile_on else 0,
        "device_mib": max(sum(col("left_device_bytes")) / len(rows), sum(col("right_device_bytes")) / len(rows)) / (1024.0 ** 2) if profile_on else 0.0,
        "peak_rss_mib": peak_rss_mib,
        "sampled": int(rows[0]["sampled"]),
        "matched_mean": sum(col("matched")) / len(rows),
        "valid_mean": sum(col("valid")) / len(rows),
    }
    if timeline_trace and profile_on:
        rec["timeline"] = extract_timeline_trace(p.stderr, warmup)
    if keep_kernels:
        rec["kernels"] = extract_kernel_info(p.stderr)
    return rec


CAND_B1 = {"SGBM_SGM_MODE": 0, "SGBM_SGM_WG": 16}
CAND_A_V21 = {"SGBM_SGM_MODE": 4, "SGBM_SGM_SUB_WG": 8, "SGBM_SGM_WG": 16, "SGBM_SGM_ROLLING_MIN": 1}
CAND_B_V21 = {"SGBM_SGM_MODE": 4, "SGBM_SGM_SUB_WG": 16, "SGBM_SGM_WG": 32, "SGBM_SGM_ROLLING_MIN": 1}
CAND_C_V21 = {
    "SGBM_SGM_BIDIR_H": 1,
    "SGBM_SGM_WG_H0": 32,
    "SGBM_SGM_MODE_V": 4,
    "SGBM_SGM_SUB_WG_V": 8,
    "SGBM_SGM_WG_V": 16,
    "SGBM_SGM_ROLLING_MIN": 1,
}
