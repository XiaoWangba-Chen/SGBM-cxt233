#!/usr/bin/env python3
"""Shared locked benchmark, telemetry, and correctness utilities for SGBM GPU V2.3."""
import csv
import fcntl
import glob
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parent.parent
BUILD_GPU = ROOT / "experiment-build/host-v23"
BUILD_CPU = ROOT / "experiment-build/host-cpu"
OUT_ROOT = ROOT / "experiment-build/v2.3-results"
DATA_DIR = Path("/home/cxt/SB/zjl_uav/sgbm-benchmark-v2.0/next-20261123/data-hover35")
LOCAL_LOCK = Path("/tmp/sgbm-local-benchmark.lock")
NV_CACHE = Path("/tmp/v23-integrated-nv-cache")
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
        return None
    return {
        "mean": sum(vals) / len(vals),
        "p50": percentile(vals, 0.50),
        "p95": percentile(vals, 0.95),
        "p99": percentile(vals, 0.99),
        "min": min(vals),
        "max": max(vals),
    }


def sample_host_telemetry():
    tel = {}
    # CPU frequencies (MHz)
    freqs = []
    for p in sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq")):
        try:
            freqs.append(int(Path(p).read_text().strip()) / 1000.0)
        except Exception:
            pass
    if freqs:
        tel["cpu_mhz_mean"] = round(sum(freqs) / len(freqs), 1)
        tel["cpu_mhz_max"] = round(max(freqs), 1)

    # Thermal zones (C)
    temps = {}
    for tz in sorted(glob.glob("/sys/class/thermal/thermal_zone*")):
        try:
            ttype = (Path(tz) / "type").read_text().strip()
            tval = int((Path(tz) / "temp").read_text().strip()) / 1000.0
            temps[f"{Path(tz).name}:{ttype}"] = round(tval, 1)
        except Exception:
            pass
    if temps:
        tel["thermal_c"] = temps

    # Intel iGPU sysfs frequency if available
    for gp in glob.glob("/sys/class/drm/card*/gt_cur_freq_mhz") + glob.glob("/sys/class/drm/card*/gt/gt0/rps_cur_freq_mhz"):
        try:
            tel["intel_gt_cur_mhz"] = int(Path(gp).read_text().strip())
            break
        except Exception:
            pass

    # NVIDIA GPU telemetry via nvidia-smi
    try:
        nv = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,clocks.current.graphics,clocks.current.memory,temperature.gpu,power.draw,power.limit,pstate,clocks_throttle_reasons.active",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        ).strip()
        if nv:
            parts = [x.strip() for x in nv.splitlines()[0].split(",")]
            if len(parts) >= 8:
                tel["nvidia"] = {
                    "name": parts[0],
                    "gfx_mhz": float(parts[1]) if parts[1].replace(".", "", 1).isdigit() else parts[1],
                    "mem_mhz": float(parts[2]) if parts[2].replace(".", "", 1).isdigit() else parts[2],
                    "temp_c": float(parts[3]) if parts[3].replace(".", "", 1).isdigit() else parts[3],
                    "power_w": float(parts[4]) if parts[4].replace(".", "", 1).isdigit() else parts[4],
                    "power_limit_w": float(parts[5]) if parts[5].replace(".", "", 1).isdigit() else parts[5],
                    "pstate": parts[6],
                    "throttle_mask": parts[7],
                }
    except Exception:
        pass
    return tel


def check_foreign_gpu_procs():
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
            if comm in (
                "custom_benchmark",
                "sgbm_benchmark",
                "sgm_correctness",
                "opencl_sweep",
                "opencl_correctness",
                "wta_correctness",
                "feature_correctness",
                "v23_buffer_switch_test",
            ):
                bad.append({"pid": pid, "cmd": parts[2][:120]})
    except Exception:
        pass
    return bad


def run_locked_cmd(cmd, env, timeout=2400):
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
        stray = check_foreign_gpu_procs()
        retries = 0
        while stray and retries < 30:
            time.sleep(0.5)
            stray = check_foreign_gpu_procs()
            retries += 1
        tel_pre = sample_host_telemetry()
        t0 = time.monotonic()
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
        wall_s = time.monotonic() - t0
        tel_post = sample_host_telemetry()
        fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    return p, wall_s, lock_wait_s, stray, {"pre": tel_pre, "post": tel_post}


def clean_base_env():
    return {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("SGBM_") and not k.startswith("AI1_")
    }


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
        recs.append(
            {
                "launches": int(m.group(1)),
                "kern_event_sum_ms": float(m.group(2)),
                "all_event_sum_ms": float(m.group(3)),
                "kern_span_ms": float(m.group(4)),
                "gpu_span_ms": float(m.group(5)),
                "gpu_gap_ms": float(m.group(6)),
            }
        )
    skip = warmup * 2
    if len(recs) <= skip:
        return None
    measured = recs[skip:]
    n_pairs = len(measured) // 2
    if n_pairs == 0:
        return None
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
        "gpu_span_p95_ms": stat_dict(pair_gpu_span)["p95"],
    }


def run_gpu_benchmark(
    device: str,
    label: str,
    opt_env: dict,
    tile: int = 32,
    ring: bool = True,
    wg: int = 16,
    frames: int = 20,
    warmup: int = 5,
    profile_on: bool = True,
    timeline_trace: bool = True,
    keep_kernels: bool = False,
    save_raw_dir: Path = None,
):
    env = {
        **clean_base_env(),
        "SGBM_CL_DEVICE": device,
        "SGBM_STREAM_TILE": str(tile),
        "SGBM_STREAM_RING": "1" if ring else "0",
        "SGBM_CL_WG": str(wg),
        "SGBM_CL_LAYOUT": "4",
        "SGBM_CONFIG_TRACE": "1",
        "OPENBLAS_NUM_THREADS": "1",
        **{k: str(v) for k, v in opt_env.items()},
    }
    env["SGBM_PROFILE"] = "1" if profile_on else "0"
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
    p, wall_s, lock_wait_s, stray, telemetry = run_locked_cmd(cmd, env, timeout=2400)
    if save_raw_dir is not None:
        save_raw_dir.mkdir(parents=True, exist_ok=True)
        (save_raw_dir / f"{device}-{label}.csv").write_text(p.stdout)
        (save_raw_dir / f"{device}-{label}.log").write_text(p.stderr)
    if p.returncode != 0:
        raise RuntimeError(f"Benchmark failed ({device} {label} T={tile} Ring={int(ring)}):\n{p.stderr[-1000:]}")

    lines = p.stdout.splitlines()
    hdr = next(i for i, x in enumerate(lines) if x.startswith("frame,processing_ms,"))
    ncols = len(lines[hdr].split(","))
    rows = list(
        csv.DictReader(
            [lines[hdr]]
            + [x for x in lines[hdr + 1 :] if x.split(",")[0].isdigit() and len(x.split(",")) == ncols]
        )
    )
    if len(rows) != frames:
        raise RuntimeError(f"Expected {frames} rows, got {len(rows)} for {device} {label}")

    col = lambda k: [float(r[k]) for r in rows]
    pair_series = lambda k: [float(r["left_" + k]) + float(r["right_" + k]) for r in rows]
    pair_mean = lambda k: sum(pair_series(k)) / len(rows)
    pair_p50 = lambda k: percentile(pair_series(k), 0.50)

    events_profiled = int(float(rows[0]["left_events_profiled"])) == 1
    rss_m = re.search(r"peak_rss_kib=(\d+)", p.stderr)
    peak_rss_mib = int(rss_m.group(1)) / 1024.0 if rss_m else None

    dev_bytes = int(max(max(col("left_device_bytes")), max(col("right_device_bytes"))))
    dev_mib = dev_bytes / (1024.0 ** 2)

    left_spk = sum(col("left_speckle_ms")) / len(rows)
    right_spk = sum(col("right_speckle_ms")) / len(rows)
    spk_total = left_spk + right_spk
    remap_m = sum(col("remap_ms")) / len(rows)
    pair_m = sum(col("pair_ms")) / len(rows)
    lr_m = sum(col("lr_ms")) / len(rows)
    depth_m = sum(col("depth_ms")) / len(rows)
    post_m = sum(col("post_ms")) / len(rows)
    enq_m = pair_mean("enqueue")
    wait_m = pair_mean("wait")

    active_fmode = int(float(rows[0]["left_active_fmode"]))
    active_cfg = {
        "events_profiled": events_profiled,
        "bt_scratch_allocated": int(float(rows[0]["left_bt_scratch_allocated"])) == 1,
        "fast_queue_active": int(float(rows[0]["left_fast_queue_active"])) == 1,
        "active_ring": int(float(rows[0]["left_active_ring"])),
        "active_fmode": active_fmode,
        "wta_execution_path": (
            "AI2_full_fused_ud_wta (A1)"
            if active_fmode == 1
            else "AI2_grp_reduce_plus_wta_slim (A2)"
            if active_fmode == 2
            else f"AI1_wta_tile_coop_lanes_{int(float(rows[0]['left_active_wta_coop']))}"
            if int(float(rows[0]["left_active_wta_coop"])) > 0
            else "V20_wta_tile_scalar"
        ),
        "active_fuse_sub_wg": int(float(rows[0]["left_active_fuse_sub_wg"])),
        "active_bt_fusion_x": int(float(rows[0]["left_active_bt_fusion_x"])),
        "active_slide_y": int(float(rows[0]["left_active_slide_y"])),
        "active_wta_coop": int(float(rows[0]["left_active_wta_coop"])),
        "active_bidir_h": int(float(rows[0]["left_active_bidir_h"])),
        "active_mode_h0": int(float(rows[0]["left_active_mode_h0"])),
        "active_mode_h1": int(float(rows[0]["left_active_mode_h1"])),
        "active_mode_v": int(float(rows[0]["left_active_mode_v"])),
    }

    if events_profiled:
        p0 = pair_mean("path0")
        p1 = pair_mean("path1")
        p2 = pair_mean("path2")
        wta = pair_mean("wta_gpu")
        sgm = p0 + p1 + p2
        bt_m = pair_mean("bt_gpu")
        bt_fused_m = pair_mean("bt_block_fused")
        box_h_m = pair_mean("box_h")
        box_v_m = pair_mean("box_v")
        block_m = pair_mean("block_gpu")
        cost_total_m = bt_m + bt_fused_m + block_m
        h2d_m = pair_mean("h2d")
        feat_m = pair_mean("feature_gpu")
        d2h_m = pair_mean("d2h")
        dcopy_m = pair_mean("device_copy_ms")
        sgm_p50 = percentile(
            [a + b + c for a, b, c in zip(pair_series("path0"), pair_series("path1"), pair_series("path2"))],
            0.50,
        )
        wta_p50 = pair_p50("wta_gpu")
        sgm_plus_wta = sgm + wta
        tl = extract_timeline_trace(p.stderr, warmup) if timeline_trace else None
    else:
        p0 = p1 = p2 = wta = sgm = bt_m = bt_fused_m = box_h_m = box_v_m = block_m = cost_total_m = None
        h2d_m = feat_m = d2h_m = dcopy_m = sgm_p50 = wta_p50 = sgm_plus_wta = tl = None

    rec = {
        "device": device,
        "label": label,
        "tile": tile,
        "ring": ring,
        "wg": wg,
        "frames": frames,
        "warmup": warmup,
        "profile_on": profile_on,
        "env": opt_env,
        "active_config": active_cfg,
        "wall_s": wall_s,
        "lock_wait_s": lock_wait_s,
        "foreign_gpu_procs": stray,
        "telemetry": telemetry,
        "processing_ms": stat_dict(col("processing_ms")),
        "cpu_ms": stat_dict(col("cpu_ms")),
        "submit_wait_ms": stat_dict(col("submit_wait_ms")),
        # Always-collected Host CPU & Pipeline stage timings (independent of Profile=0/1!)
        "remap_mean_ms": remap_m,
        "pair_mean_ms": pair_m,
        "left_speckle_mean_ms": left_spk,
        "right_speckle_mean_ms": right_spk,
        "speckle_mean_ms": spk_total,
        "lr_mean_ms": lr_m,
        "depth_mean_ms": depth_m,
        "post_mean_ms": post_m,
        "enqueue_ms": enq_m,
        "wait_ms": wait_m,
        "gpu_host_wall_ms": pair_m - spk_total,
        # Always-collected Buffer & Launch counters (independent of Profile=0/1!)
        "launches": pair_mean("launches"),
        "bt_rows": pair_mean("bt_rows"),
        "horizontal_rows": pair_mean("horizontal_rows"),
        "halo_repeat_rows": pair_mean("halo_repeat_rows"),
        "device_copies": pair_mean("device_copies"),
        "device_copy_bytes": int(pair_mean("device_copy_bytes")),
        "device_bytes": dev_bytes,
        "device_mib": dev_mib,
        "peak_rss_mib": peak_rss_mib,
        # GPU OpenCL Event timings (explicitly null when events_profiled == False!)
        "h2d_ms": h2d_m,
        "feature_ms": feat_m,
        "bt_ms": bt_m,
        "bt_block_fused_ms": bt_fused_m,
        "box_h_ms": box_h_m,
        "box_v_ms": box_v_m,
        "block_ms": block_m,
        "cost_total_ms": cost_total_m,
        "path0_lr_ms": p0,
        "path1_rl_ms": p1,
        "path2_ud_ms": p2,
        "sgm_total_ms": sgm,
        "sgm_p50_ms": sgm_p50,
        "wta_ms": wta,
        "wta_p50_ms": wta_p50,
        "sgm_plus_wta_ms": sgm_plus_wta,
        "d2h_ms": d2h_m,
        "device_copy_ms": dcopy_m,
        "timeline": tl,
        # Quality counters
        "sampled": int(rows[0]["sampled"]),
        "matched_mean": sum(col("matched")) / len(rows),
        "valid_mean": sum(col("valid")) / len(rows),
    }
    if keep_kernels:
        rec["kernels"] = extract_kernel_info(p.stderr)
    return rec


# Canonical V2.3 Ablation Definitions (J0 - J8)
ENV_J0_V20 = {
    "SGBM_SGM_MODE": 0,
    "SGBM_SGM_WG": 16,
}

ENV_J1_AI1_ONLY = {
    "AI1_BT_BLOCK_REGISTER_X": 16,
    "AI1_BLOCK_SLIDE_Y": 4,
    "AI1_WTA_COOP_LANES": 4,
    "SGBM_SGM_MODE": 0,
    "SGBM_SGM_WG": 16,
}

ENV_AI2_SGM_CORE = {
    "SGBM_SGM_BIDIR_H": 1,
    "SGBM_SGM_WG_H0": 32,
    "SGBM_SGM_MODE_V": 4,
    "SGBM_SGM_SUB_WG_V": 8,
    "SGBM_SGM_WG_V": 16,
    "SGBM_SGM_ROLLING_MIN": 1,
    "SGBM_SGM_COALESCED_SUB8": 1,
    "SGBM_SGM_PREFETCH_C": 2,
    "SGBM_SGM_HOST_OPT": 1,
}

ENV_J2_AI2_ONLY = {
    **ENV_AI2_SGM_CORE,
    "SGBM_SGM_FUSE_WTA": 1,
}

# J3: AI1 BT/Block + AI2 SGM + AI1 Cooperative WTA (FUSE_WTA=0)
ENV_J3_COOP_WTA = {
    "AI1_BT_BLOCK_REGISTER_X": 16,
    "AI1_BLOCK_SLIDE_Y": 4,
    "AI1_WTA_COOP_LANES": 4,
    **ENV_AI2_SGM_CORE,
    "SGBM_SGM_FUSE_WTA": 0,
    "SGBM_OMIT_BT_SCRATCH": 0,
}

# J4: AI1 BT/Block + AI2 SGM/WTA Full Fusion (FUSE_WTA=1, standalone WTA skipped)
ENV_J4_FUSE1 = {
    "AI1_BT_BLOCK_REGISTER_X": 16,
    "AI1_BLOCK_SLIDE_Y": 4,
    "AI1_WTA_COOP_LANES": 4,
    **ENV_AI2_SGM_CORE,
    "SGBM_SGM_FUSE_WTA": 1,
    "SGBM_OMIT_BT_SCRATCH": 0,
}

# J5: AI1 BT/Block + AI2 SGM Group Reduction + Slim WTA (FUSE_WTA=2, uses bt_scratch_)
ENV_J5_FUSE2 = {
    "AI1_BT_BLOCK_REGISTER_X": 16,
    "AI1_BLOCK_SLIDE_Y": 4,
    "AI1_WTA_COOP_LANES": 4,
    **ENV_AI2_SGM_CORE,
    "SGBM_SGM_FUSE_WTA": 2,
    "SGBM_OMIT_BT_SCRATCH": 0,
}

# J6: Joint Automatic Hybrid Dispatch (FUSE_WTA=3)
ENV_J6_FUSE3 = {
    "AI1_BT_BLOCK_REGISTER_X": 16,
    "AI1_BLOCK_SLIDE_Y": 4,
    "AI1_WTA_COOP_LANES": 4,
    **ENV_AI2_SGM_CORE,
    "SGBM_SGM_FUSE_WTA": 3,
    "SGBM_OMIT_BT_SCRATCH": 0,
}

# Low-register / pure-Mode4 conservative joint candidate (Sub16 + Mode4 H + FUSE_WTA=1)
ENV_J_SUB16_SAFE = {
    "AI1_BT_BLOCK_REGISTER_X": 16,
    "AI1_BLOCK_SLIDE_Y": 4,
    "AI1_WTA_COOP_LANES": 4,
    "SGBM_SGM_MODE": 4,
    "SGBM_SGM_SUB_WG": 16,
    "SGBM_SGM_WG": 32,
    "SGBM_SGM_ROLLING_MIN": 1,
    "SGBM_SGM_FUSE_WTA": 1,
    "SGBM_SGM_HOST_OPT": 1,
    "SGBM_OMIT_BT_SCRATCH": 1,
}

# Mali 8-wide warp aligned non-bidir Mode4 Sub8 Coalesced joint candidate
ENV_J_SUB8_MODE4 = {
    "AI1_BT_BLOCK_REGISTER_X": 16,
    "AI1_BLOCK_SLIDE_Y": 4,
    "AI1_WTA_COOP_LANES": 4,
    "SGBM_SGM_MODE": 4,
    "SGBM_SGM_SUB_WG": 8,
    "SGBM_SGM_WG": 16,
    "SGBM_SGM_ROLLING_MIN": 1,
    "SGBM_SGM_COALESCED_SUB8": 2,
    "SGBM_SGM_PREFETCH_C": 2,
    "SGBM_SGM_FUSE_WTA": 1,
    "SGBM_SGM_HOST_OPT": 1,
    "SGBM_OMIT_BT_SCRATCH": 1,
}
