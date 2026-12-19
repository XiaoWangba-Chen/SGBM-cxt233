#!/usr/bin/env python3
"""Controlled N6 runner with thermal gate, periodic telemetry, budget guard, C/G/T/L & sustained load accounting, and self-test."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

if not __debug__:
    raise RuntimeError("Validation requires Python assertions")

STAGE_COLS = [
    "feature_gpu", "bt_gpu", "block_gpu", "bt_block_fused",
    "path0", "path1", "path2", "wta_gpu", "gather_ms", "patch_ms",
    "h2d", "d2h", "device_copy_ms",
]
KERNEL_STAGE_COLS = [
    "feature_gpu", "bt_gpu", "block_gpu", "bt_block_fused",
    "path0", "path1", "path2", "wta_gpu", "gather_ms", "patch_ms",
]
TRANSFER_STAGE_COLS = ["h2d", "d2h", "device_copy_ms"]
COUNT_KEYS = ["sampled", "matched", "valid", "left_positive", "right_outside", "lr_candidates", "lr_rejected"]

NOMINAL_CPU0_KHZ = 2016000
NOMINAL_CPU4_KHZ = 2208000
NOMINAL_GPU_HZ = 900000000
NOMINAL_DMC_HZ = 2736000000
THROTTLE_GPU_MC = 78500


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def nearest_rank_p95(values):
    s = sorted(values)
    return s[math.ceil(0.95 * len(s)) - 1]


def read_board_telemetry():
    info = {"ts": round(time.time(), 3)}
    for p in sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_cur_freq")):
        try:
            info[p.parent.parent.name + "_khz"] = int(p.read_text().strip())
        except OSError:
            pass
    for p in sorted(Path("/sys/class/devfreq").glob("*/cur_freq")):
        try:
            info["devfreq_" + p.parent.name] = int(p.read_text().strip())
        except OSError:
            pass
    for p in sorted(Path("/sys/class/thermal").glob("thermal_zone*/temp")):
        try:
            z = p.parent.name
            tname = (p.parent / "type").read_text().strip() if (p.parent / "type").exists() else z
            info[f"temp_{tname}"] = int(p.read_text().strip())
        except OSError:
            pass
    try:
        info["loadavg"] = Path("/proc/loadavg").read_text().strip()
    except OSError:
        pass
    return info


def evaluate_thermal_samples(samples):
    """Pre-registered thermal disturbance check over telemetry samples."""
    reasons = []
    max_gpu_mc = None
    min_gpu_hz = None
    min_cpu0_khz = None
    min_cpu4_khz = None
    first_throttle_offset_s = None
    t0 = samples[0].get("ts") if samples else None
    for s in samples:
        disturbed_here = False
        t_gpu = s.get("temp_gpu-thermal")
        if t_gpu is not None:
            max_gpu_mc = t_gpu if max_gpu_mc is None else max(max_gpu_mc, t_gpu)
            if t_gpu >= THROTTLE_GPU_MC:
                reasons.append(f"gpu_temp>={THROTTLE_GPU_MC}({t_gpu})")
                disturbed_here = True
        g_hz = s.get("devfreq_27800000.gpu")
        if g_hz is not None:
            min_gpu_hz = g_hz if min_gpu_hz is None else min(min_gpu_hz, g_hz)
            if g_hz < NOMINAL_GPU_HZ:
                reasons.append(f"gpu_freq<{NOMINAL_GPU_HZ}({g_hz})")
                disturbed_here = True
        c0 = s.get("cpu0_khz")
        if c0 is not None:
            min_cpu0_khz = c0 if min_cpu0_khz is None else min(min_cpu0_khz, c0)
            if c0 < NOMINAL_CPU0_KHZ:
                reasons.append(f"cpu0_freq<{NOMINAL_CPU0_KHZ}({c0})")
                disturbed_here = True
        c4 = s.get("cpu4_khz")
        if c4 is not None:
            min_cpu4_khz = c4 if min_cpu4_khz is None else min(min_cpu4_khz, c4)
            if c4 < NOMINAL_CPU4_KHZ:
                reasons.append(f"cpu4_freq<{NOMINAL_CPU4_KHZ}({c4})")
                disturbed_here = True
        if disturbed_here and first_throttle_offset_s is None and t0 is not None and s.get("ts") is not None:
            first_throttle_offset_s = round(s["ts"] - t0, 3)
    unique_reasons = sorted(set(reasons))
    return dict(
        thermal_disturbed=bool(unique_reasons),
        thermal_reasons=unique_reasons,
        max_gpu_mc=max_gpu_mc,
        min_gpu_hz=min_gpu_hz,
        min_cpu0_khz=min_cpu0_khz,
        min_cpu4_khz=min_cpu4_khz,
        first_throttle_offset_s=first_throttle_offset_s,
        sample_count=len(samples),
    )


def wait_for_thermal_gate(max_gpu_mc: int, max_wait_s: float = 240.0):
    t0 = time.monotonic()
    while True:
        tel = read_board_telemetry()
        t_gpu = tel.get("temp_gpu-thermal", 0)
        g_hz = tel.get("devfreq_27800000.gpu", NOMINAL_GPU_HZ)
        c0 = tel.get("cpu0_khz", NOMINAL_CPU0_KHZ)
        c4 = tel.get("cpu4_khz", NOMINAL_CPU4_KHZ)
        dmc = tel.get("devfreq_dmc", NOMINAL_DMC_HZ)
        ready = (
            t_gpu < max_gpu_mc
            and g_hz >= NOMINAL_GPU_HZ
            and c0 >= NOMINAL_CPU0_KHZ
            and c4 >= NOMINAL_CPU4_KHZ
            and dmc >= NOMINAL_DMC_HZ
        )
        if ready:
            return round(time.monotonic() - t0, 3), tel
        if time.monotonic() - t0 >= max_wait_s:
            raise RuntimeError(
                f"Thermal gate timeout after {max_wait_s}s: Tgpu={t_gpu} gpu={g_hz} c0={c0} c4={c4} dmc={dmc}"
            )
        time.sleep(2.0)


def read_budget_used(ledger_path: Path) -> float:
    if not ledger_path or not ledger_path.exists():
        return 0.0
    total = 0.0
    for ln in ledger_path.read_text().splitlines():
        ln = ln.strip()
        if not ln:
            continue
        rec = json.loads(ln)
        total += float(rec.get("seconds", 0.0))
    return total


def check_budget_guard(ledger_path: Path, budget_limit: float, reserve_budget: float, requested_timeout: int) -> int:
    used = read_budget_used(ledger_path)
    remaining = budget_limit - used - reserve_budget
    if remaining <= 1.0:
        raise RuntimeError(
            f"Budget guard blocked launch: used={used:.3f}s, limit={budget_limit:.1f}s, reserve={reserve_budget:.1f}s"
        )
    return max(1, min(int(requested_timeout), int(math.floor(remaining))))


def parse_csv_rows(csv_text: str, expected_frames: int):
    lines = [ln for ln in csv_text.splitlines() if ln.strip()]
    if lines and lines[0].startswith("arm_release_ver:"):
        lines = lines[1:]
    assert lines, "Empty CSV output"
    rows = list(csv.DictReader(lines))
    assert len(rows) == expected_frames, f"Expected {expected_frames} frames, got {len(rows)}"
    assert [int(r["frame"]) for r in rows] == list(range(expected_frames)), "Frame index mismatch or drop"
    return rows


def parse_and_verify_log(log_text: str, total_frames: int, expect_gpu_side: str,
                         expect_ud_kernel: str, expect_path_slide, phase: str,
                         expect_markers=None):
    m = re.search(
        r"peak_rss_kib=(\d+) produced=(\d+) rejected=(\d+) processing_failures=(\d+) output_failures=(\d+)",
        log_text,
    )
    assert m, "Missing final summary line in log"
    rss_kib, produced, rejected, proc_fail, out_fail = (int(m.group(i)) for i in range(1, 6))
    assert produced == total_frames, f"produced={produced} != {total_frames}"
    assert rejected == 0 and proc_fail == 0 and out_fail == 0, (
        f"Non-zero failures: rejected={rejected} proc_fail={proc_fail} out_fail={out_fail}"
    )
    if expect_gpu_side:
        assert "explicit no fallback" in log_text, "Missing explicit no fallback marker"
    if phase in ("audit", "profile") and expect_path_slide is not None:
        assert f"path_slide={expect_path_slide}" in log_text, f"Missing path_slide={expect_path_slide}"
    if expect_markers:
        for mk in expect_markers:
            assert mk in log_text, f"Missing expected log marker: {mk}"
    if phase in ("audit", "profile") and expect_gpu_side:
        duals = [
            dict(tok.split("=", 1) for tok in ln.split()[1:])
            for ln in log_text.splitlines()
            if ln.startswith("dual min=")
        ]
        assert len(duals) == total_frames, f"Expected {total_frames} dual lines, got {len(duals)}"
        assert all(d["ud"] == expect_ud_kernel and d["fused_calls"] == "19" for d in duals), (
            f"Unexpected ud kernel in dual trace: {duals}"
        )
        horiz = [
            dict(tok.split("=", 1) for tok in ln.split()[1:])
            for ln in log_text.splitlines()
            if ln.startswith(f"horiz side={expect_gpu_side} ")
        ]
        assert len(horiz) == total_frames, f"Expected {total_frames} horiz lines, got {len(horiz)}"
        assert all(
            d["eff"] == "path_bidir_coal_h16_h12" and d["calls"] == "19" and d["reject"] == "none"
            for d in horiz
        ), f"Unexpected horiz kernel: {horiz}"
    timeline = []
    for ln in log_text.splitlines():
        if ln.startswith("timeline_trace "):
            timeline.append({k: float(v) for k, v in (tok.split("=", 1) for tok in ln.split()[1:])})
    return dict(rss_kib=rss_kib, produced=produced, timeline=timeline)


def verify_profile_frame_metrics(row: dict, gpu_side: str, tl_entry: dict = None, expect_events: int = None):
    c_ms = float(row["cpu_ms"])
    assert math.isfinite(c_ms) and c_ms > 0
    if not gpu_side:
        return dict(C=c_ms, G=0.0, T=c_ms, kern_ms=0.0, transfer_ms=0.0, gpu_span_ms=0.0, gpu_gap_ms=0.0, profiled_events=0)
    assert int(row[f"{gpu_side}_events_profiled"]) == 1, "events_profiled must be 1 in profile phase"
    g_all = float(row[f"{gpu_side}_all_event_sum_ms"])
    g_kern = float(row[f"{gpu_side}_kern_event_sum_ms"])
    g_xfer = float(row[f"{gpu_side}_transfer_copy_ms"])
    g_span = float(row[f"{gpu_side}_gpu_span_ms"])
    g_gap = float(row[f"{gpu_side}_gpu_gap_ms"])
    n_ev = int(row[f"{gpu_side}_profiled_events"])
    assert n_ev > 0, "Zero profiled GPU events"
    if expect_events is not None:
        assert n_ev == expect_events, f"profiled_events mismatch: {n_ev} != {expect_events}"
    stage_kern = sum(float(row[f"{gpu_side}_{s}"]) for s in KERNEL_STAGE_COLS)
    stage_xfer = sum(float(row[f"{gpu_side}_{s}"]) for s in TRANSFER_STAGE_COLS)
    stage_all = stage_kern + stage_xfer
    assert abs(g_kern - stage_kern) < 1e-3, f"kern mismatch: {g_kern} vs {stage_kern}"
    assert abs(g_xfer - stage_xfer) < 1e-3, f"xfer mismatch: {g_xfer} vs {stage_xfer}"
    assert abs(g_all - (g_kern + g_xfer)) < 1e-3, f"all mismatch: {g_all} vs {g_kern + g_xfer}"
    assert abs(g_all - stage_all) < 1e-3, f"stage_all mismatch: {g_all} vs {stage_all}"
    assert abs(g_gap - (g_span - g_all)) < 1e-3, f"gap mismatch: {g_gap} vs {g_span - g_all}"
    if tl_entry is not None:
        assert abs(g_all - tl_entry["all_event_sum_ms"]) < 1e-3, (
            f"timeline mismatch: {g_all} vs {tl_entry['all_event_sum_ms']}"
        )
        assert abs(g_kern - tl_entry["kern_event_sum_ms"]) < 1e-3
    return dict(
        C=c_ms,
        G=g_all,
        T=c_ms + g_all,
        kern_ms=g_kern,
        transfer_ms=g_xfer,
        gpu_span_ms=g_span,
        gpu_gap_ms=g_gap,
        profiled_events=n_ev,
    )


def run_selftest():
    """Verify CSV/log parsing, metric cross-checks, thermal disturbance, budget guard, timeout."""
    hdr = (
        "frame,processing_ms,submit_wait_ms,cpu_ms,"
        + ",".join(COUNT_KEYS)
        + ",left_events_profiled,left_box_v,"
        + ",".join(f"left_{s}" for s in STAGE_COLS)
        + ",left_all_event_sum_ms,left_kern_event_sum_ms,left_transfer_copy_ms,"
        "left_gpu_span_ms,left_gpu_gap_ms,left_profiled_events\n"
    )
    row0 = (
        "0,405.0,405.2,445.0,31008,8324,8314,9809,0,9809,1485,1,31.70,"
        "4.10,0.0,31.70,107.00,83.80,0.0,108.00,0.0,0.0,0.0,0.40,0.40,10.00,"
        "345.40,334.60,10.80,373.00,27.60,120\n"
    )
    row1 = (
        "1,406.0,406.3,446.0,31008,8406,8406,10031,0,10031,1625,1,31.70,"
        "4.10,0.0,31.70,107.10,83.70,0.0,108.10,0.0,0.0,0.0,0.40,0.40,10.00,"
        "345.50,334.70,10.80,373.00,27.50,120\n"
    )
    csv_text = "arm_release_ver: g24p0-00eac0, rk_so_ver: 10\n" + hdr + row0 + row1
    rows = parse_csv_rows(csv_text, 2)
    log_lines = [
        "OpenCL SGM selected=Mali-G52 r1p0 OpenCL C1.2, explicit no fallback",
        "dispatch neon=1 avx2=0 narrow=1 path_slide=1 final_argmin=0 raw8_window=1 raw8_bytes=88192 raw8_reject=none",
    ]
    for ka, al in [(335.0, 345.8), (335.1, 345.9), (334.60, 345.40), (334.70, 345.50)]:
        log_lines.append(f"timeline_trace launches=80 kern_event_sum_ms={ka} all_event_sum_ms={al} kern_span_ms=370 gpu_span_ms=373.0 gpu_gap_ms={373.0-al}")
        log_lines.append("dual min=0 N=689 B_req=0 B_eff=0 reason=off ud=path_ud_wta8_16_n fused_calls=19")
        log_lines.append("horiz side=left eff=path_bidir_coal_h16_h12 calls=19 reject=none")
    log_lines.append("peak_rss_kib=295700 produced=4 rejected=0 processing_failures=0 output_failures=0")
    parsed_log = parse_and_verify_log(
        "\n".join(log_lines), 4, "left", "path_ud_wta8_16_n", 1, "profile",
        expect_markers=["raw8_window=1", "raw8_reject=none"],
    )
    for i, r in enumerate(rows):
        m = verify_profile_frame_metrics(r, "left", parsed_log["timeline"][2 + i], expect_events=120)
        assert abs(m["T"] - (m["C"] + m["G"])) < 1e-9

    # Negative tests
    for bad_name, fn in [
        ("dropped_frame", lambda: parse_csv_rows(hdr + row0, 2)),
        ("wrong_frame_idx", lambda: parse_csv_rows(hdr + row1, 1)),
        ("rejected_frame", lambda: parse_and_verify_log(
            "\n".join(log_lines[:-1] + ["peak_rss_kib=295700 produced=4 rejected=1 processing_failures=0 output_failures=0"]),
            4, "left", "path_ud_wta8_16_n", 1, "profile")),
        ("wrong_group_marker", lambda: parse_and_verify_log(
            "\n".join(log_lines), 4, "left", "path_ud_wta8_16_n", 1, "profile", expect_markers=["raw8_window=0"])),
        ("double_counted_box_v", lambda: verify_profile_frame_metrics(
            {**rows[0], "left_all_event_sum_ms": str(float(rows[0]["left_all_event_sum_ms"]) + 31.7)}, "left")),
        ("event_count_mismatch", lambda: verify_profile_frame_metrics(rows[0], "left", expect_events=101)),
    ]:
        failed = False
        try:
            fn()
        except AssertionError:
            failed = True
        assert failed, f"Expected failure for {bad_name}"

    # Thermal disturbance checks + first throttle offset
    clean = evaluate_thermal_samples([
        {"ts": 100.0, "temp_gpu-thermal": 62000, "devfreq_27800000.gpu": 900000000, "cpu0_khz": 2016000, "cpu4_khz": 2208000}
    ])
    assert not clean["thermal_disturbed"] and clean["first_throttle_offset_s"] is None
    throttled = evaluate_thermal_samples([
        {"ts": 100.0, "temp_gpu-thermal": 64000, "devfreq_27800000.gpu": 900000000, "cpu0_khz": 2016000, "cpu4_khz": 2208000},
        {"ts": 118.5, "temp_gpu-thermal": 78600, "devfreq_27800000.gpu": 300000000, "cpu0_khz": 2016000, "cpu4_khz": 2208000},
    ])
    assert throttled["thermal_disturbed"] and abs(throttled["first_throttle_offset_s"] - 18.5) < 1e-6

    # Budget guard check
    with tempfile.TemporaryDirectory() as td:
        lp = Path(td) / "budget.jsonl"
        lp.write_text(json.dumps({"seconds": 225.0}) + "\n")
        assert check_budget_guard(lp, 300.0, 0.0, 120) == 75
        blocked = False
        try:
            check_budget_guard(lp, 300.0, 75.0, 120)
        except RuntimeError:
            blocked = True
        assert blocked, "Budget guard should block when remaining <= reserve"

    print("PASS run_n6.py selftest: CSV/log/event/group/thermal/budget checks")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["audit", "profile", "speed", "sustained", "selftest"], required=True)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--group", help="Label e.g. N4, G2, C3, C4, cv2")
    parser.add_argument("--backend", default="split_a_neon")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--device", default="Mali")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--frames", type=int, default=2)
    parser.add_argument("--ud-kernel", default="path_ud_wta8_16_n")
    parser.add_argument("--path-slide", type=int, default=1)
    parser.add_argument("--expect-marker", action="append", default=[])
    parser.add_argument("--expect-events", type=int, default=None)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--ledger", type=Path, help="Append wall seconds to budget.jsonl")
    parser.add_argument("--budget-limit", type=float, default=300.0)
    parser.add_argument("--reserve-budget", type=float, default=0.0)
    parser.add_argument("--thermal-gate", action="store_true", help="Wait for Tgpu < max-start-gpu-mc and nominal freqs")
    parser.add_argument("--max-start-gpu-mc", type=int, default=65000)
    parser.add_argument("--sample-interval", type=float, default=0.5)
    parser.add_argument("--taskset", help="Optional CPU affinity mask e.g. 4-7 for OpenCV")
    parser.add_argument("--extra-env", action="append", default=[], help="KEY=VAL extra env var")
    args = parser.parse_args()

    if args.phase == "selftest":
        run_selftest()
        return

    import cv2

    binary, data, output = args.binary.resolve(), args.data.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)

    effective_timeout = args.timeout
    if args.ledger:
        effective_timeout = check_budget_guard(args.ledger, args.budget_limit, args.reserve_budget, args.timeout)

    pairs = list(csv.DictReader((data / "pairs.csv").open()))
    names = (data / "pairs.txt").read_text().splitlines()
    gold = json.loads((data / "gold.json").read_text())
    assert names == [p["name"] for p in pairs] and len(names) == len(set(names))
    assert set(names) == set(gold) and names
    for p in pairs:
        for side in ("left", "right"):
            assert sha((data / side / p["name"]).read_bytes()) == p[side + "_sha256"]

    env = {k: v for k, v in os.environ.items() if not k.startswith(("SGBM_", "AI1_", "V24_", "ACE_UNAV_TRACE"))}
    env.update(ACE_UNAV_TRACE="summary", OPENBLAS_NUM_THREADS="1", SGBM_PROFILE="0", V24_SPECKLE_OPT="1")
    is_gpu = args.backend.startswith(("split_", "gpu_"))
    gpu_side = "left" if args.backend.startswith("split_a_") else ("right" if args.backend.startswith("split_b_") else "")
    if is_gpu:
        env.update(
            SGBM_STREAM_TILE="32", SGBM_STREAM_RING="1", SGBM_CL_WG="16", SGBM_CL_LAYOUT="4",
            AI1_BT_BLOCK_REGISTER_X="16", AI1_BLOCK_SLIDE_Y="4", AI1_WTA_COOP_LANES="4",
            SGBM_SGM_BIDIR_H="1", SGBM_SGM_WG_H0="32", SGBM_SGM_MODE_V="4",
            SGBM_SGM_SUB_WG_V="8", SGBM_SGM_WG_V="16", SGBM_SGM_ROLLING_MIN="1",
            SGBM_SGM_COALESCED_SUB8="1", SGBM_SGM_PREFETCH_C="2", SGBM_SGM_FUSE_WTA="1",
            SGBM_SGM_HOST_OPT="1", SGBM_OMIT_BT_SCRATCH="1", SGBM_CL_DEVICE=args.device,
            SGBM_SGM_BIDIR_H_V27="2",
        )
    for kv in args.extra_env:
        k, v = kv.split("=", 1)
        env[k] = v

    if args.phase == "audit":
        dumps = output / "q4"
        dumps.mkdir()
        env.update(SGBM_Q4_DIR=str(dumps), SGBM_DISPATCH_TRACE="1", SGBM_CONFIG_TRACE="1")
        warmup, frames = 0, len(names)
    elif args.phase == "profile":
        env.update(SGBM_PROFILE="1", SGBM_CONFIG_TRACE="1", SGBM_TIMELINE_TRACE="1", SGBM_DISPATCH_TRACE="1")
        warmup, frames = args.warmup, args.frames
    else:
        warmup, frames = args.warmup, args.frames

    assert frames > 0 and warmup >= 0
    if args.phase != "sustained":
        assert warmup + frames <= len(names)

    cooling_wait_s = 0.0
    if args.thermal_gate:
        cooling_wait_s, telemetry_before = wait_for_thermal_gate(args.max_start_gpu_mc)
    else:
        telemetry_before = read_board_telemetry()

    cmd = [str(binary), str(data), str(args.threads), "1", str(warmup), str(frames), "128", args.backend, "3", str(args.parallel)]
    if args.taskset:
        cmd = ["taskset", "-c", args.taskset] + cmd

    samples = [telemetry_before]
    stop_ev = threading.Event()

    def sampler():
        while not stop_ev.wait(args.sample_interval):
            samples.append(read_board_telemetry())

    t_sampler = threading.Thread(target=sampler, daemon=True)
    t_sampler.start()

    t0 = time.monotonic()
    rc = -1
    status = "error"
    try:
        with (output / "out.csv").open("wb") as out, (output / "err.log").open("wb") as err:
            rc = subprocess.run(cmd, env=env, stdout=out, stderr=err, timeout=effective_timeout).returncode
        status = "ok" if rc == 0 else f"exit_{rc}"
    except subprocess.TimeoutExpired:
        status = "timeout"
        raise
    finally:
        elapsed = time.monotonic() - t0
        stop_ev.set()
        t_sampler.join(timeout=2.0)
        telemetry_after = read_board_telemetry()
        samples.append(telemetry_after)
        with (output / "telemetry.jsonl").open("w") as tf:
            for s in samples:
                tf.write(json.dumps(s) + "\n")
        if args.ledger:
            args.ledger.parent.mkdir(parents=True, exist_ok=True)
            with args.ledger.open("a") as lf:
                lf.write(json.dumps(dict(
                    ts=time.time(), group=args.group, phase=args.phase,
                    output=str(output), seconds=round(elapsed, 3),
                    cooling_wait_s=cooling_wait_s, rc=rc, status=status
                )) + "\n")

    assert rc == 0, f"Command failed with rc={rc}"
    log_text = (output / "err.log").read_text()
    csv_text = (output / "out.csv").read_text()
    rows = parse_csv_rows(csv_text, frames)
    parsed_log = parse_and_verify_log(
        log_text, warmup + frames, gpu_side, args.ud_kernel,
        args.path_slide if not args.backend.startswith("opencv") else None, args.phase,
        expect_markers=args.expect_marker if args.phase in ("audit", "profile") else None,
    )

    gold_mismatches = []
    extra_audit_hashes = {}
    for i, row in enumerate(rows):
        name = names[(i + warmup) % len(names)]
        counts = np.array([int(row[k]) for k in COUNT_KEYS], dtype="<u8")
        actual = {"counts": sha(counts.tobytes())}
        if args.phase == "audit":
            dumps = output / "q4"
            side_masks = {}
            for side, key in enumerate(("L", "R")):
                enc = cv2.imread(str(dumps / f"frame{i}-side{side}.png"), cv2.IMREAD_UNCHANGED)
                assert enc.shape == (608, 816) and enc.dtype == np.uint16
                disp = (enc.astype(np.int32) - 32768).astype("<i2")
                actual[key] = sha(disp.tobytes())
                invalid_val = -16 if side == 0 else (-129 * 16)
                valid_mask = (disp != invalid_val).astype(np.uint8)
                side_masks[f"{key}_valid_mask"] = sha(valid_mask.tobytes())
                side_masks[f"{key}_invalid_count"] = int(np.sum(disp == invalid_val))
            lr = cv2.imread(str(dumps / f"frame{i}-lr.png"), cv2.IMREAD_UNCHANGED)
            assert lr.shape == (608, 816) and lr.dtype == np.uint8
            raw = (dumps / f"frame{i}-depth.bin").read_bytes()
            vals = np.frombuffer(raw, dtype="<f4")
            assert len(vals) == 7 + 3 * counts[2] and np.all(np.isfinite(vals))
            assert np.array_equal(vals[:7], counts)
            actual.update(lr=sha(lr.tobytes()), xyz=sha(raw[28:]))
            extra_audit_hashes[name] = side_masks
        if not args.backend.startswith("opencv"):
            for k, v in actual.items():
                if v != gold[name][k]:
                    gold_mismatches.append((i, name, k))
    assert not gold_mismatches, f"Gold mismatches: {gold_mismatches[:5]}"

    thermal_eval = evaluate_thermal_samples(samples)
    summary = dict(
        group=args.group, phase=args.phase, backend=args.backend,
        binary=str(binary), binary_sha256=sha(binary.read_bytes()),
        warmup=warmup, frames=frames, seconds=round(elapsed, 3),
        cooling_wait_s=cooling_wait_s,
        rss_kib=parsed_log["rss_kib"],
        cpu_workspace_bytes=statistics.mean(float(r["cpu_workspace_bytes"]) for r in rows),
        speckle_workspace_bytes=statistics.mean(float(r["speckle_workspace_bytes"]) for r in rows),
        gpu_buffer_bytes=max(max(int(r["left_device_bytes"]), int(r["right_device_bytes"])) for r in rows),
        telemetry_before=telemetry_before, telemetry_after=telemetry_after,
        thermal=thermal_eval,
    )
    if args.phase == "audit":
        summary["extra_audit_hashes"] = extra_audit_hashes
    elif args.phase == "profile":
        per_frame = []
        for i, r in enumerate(rows):
            tl = parsed_log["timeline"][warmup + i] if (gpu_side and len(parsed_log["timeline"]) == warmup + frames) else None
            m = verify_profile_frame_metrics(r, gpu_side, tl, expect_events=args.expect_events)
            m["frame"] = i
            m["name"] = names[(i + warmup) % len(names)]
            m["submit_wait_ms"] = float(r["submit_wait_ms"])
            m["left_ms"] = float(r["left_ms"])
            m["right_ms"] = float(r["right_ms"])
            m["match_overlap_ms"] = float(r["match_overlap_ms"])
            m["post_tail_ms"] = float(r["post_tail_ms"])
            if gpu_side:
                m["gpu_stages"] = {s: float(r[f"{gpu_side}_{s}"]) for s in STAGE_COLS}
            m["right_cpu_stages"] = {
                s: float(r[f"right_{s}_ms"])
                for s in ("prep", "bt", "window", "aggregate", "select", "speckle", "convert")
            }
            per_frame.append(m)
        summary["per_frame"] = per_frame
        for key in ("C", "G", "T", "kern_ms", "transfer_ms", "gpu_span_ms", "gpu_gap_ms"):
            summary[f"mean_{key}"] = statistics.mean(f[key] for f in per_frame)
    elif args.phase in ("speed", "sustained"):
        L = [float(r["submit_wait_ms"]) for r in rows]
        proc = [float(r["processing_ms"]) for r in rows]
        C = [float(r["cpu_ms"]) for r in rows]
        mid = len(L) // 2
        summary.update(
            L_values=L, processing_values=proc, cpu_values=C,
            L_mean=statistics.mean(L), L_median=statistics.median(L),
            L_p95=nearest_rank_p95(L), L_max=max(L),
            processing_mean=statistics.mean(proc),
            cpu_mean=statistics.mean(C),
            left_ms_mean=statistics.mean(float(r["left_ms"]) for r in rows),
            right_ms_mean=statistics.mean(float(r["right_ms"]) for r in rows),
            post_tail_ms_mean=statistics.mean(float(r["post_tail_ms"]) for r in rows),
            match_overlap_ms_mean=statistics.mean(float(r["match_overlap_ms"]) for r in rows),
        )
        if args.phase == "sustained" and mid > 0:
            summary["first_half_L_mean"] = statistics.mean(L[:mid])
            summary["second_half_L_mean"] = statistics.mean(L[mid:])
            summary["first_half_L_p95"] = nearest_rank_p95(L[:mid])
            summary["second_half_L_p95"] = nearest_rank_p95(L[mid:])
            summary["first_half_L_max"] = max(L[:mid])
            summary["second_half_L_max"] = max(L[mid:])
            summary["first_half_cpu_mean"] = statistics.mean(C[:mid])
            summary["second_half_cpu_mean"] = statistics.mean(C[mid:])
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    out_brief = dict(
        group=args.group, phase=args.phase, status="PASS",
        seconds=round(elapsed, 3), cooling_wait_s=cooling_wait_s,
        thermal_disturbed=thermal_eval["thermal_disturbed"],
        max_gpu_mc=thermal_eval["max_gpu_mc"],
        first_throttle_offset_s=thermal_eval["first_throttle_offset_s"],
    )
    for k in (
        "mean_C", "mean_G", "mean_T", "L_mean", "L_p95", "L_max", "cpu_mean",
        "first_half_L_mean", "second_half_L_mean", "first_half_cpu_mean", "second_half_cpu_mean",
    ):
        if k in summary:
            out_brief[k] = round(summary[k], 3)
    print(json.dumps(out_brief))


if __name__ == "__main__":
    main()
