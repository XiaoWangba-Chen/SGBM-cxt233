#!/usr/bin/env python3
"""RK3576 isolated build, correctness gate, A/B short screen, and 70-frame formal suite for AI 2 SGM Path."""
import csv
import glob
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

REMOTE_ROOT = Path(os.environ.get("SGM_V21_BOARD_ROOT", "/home/hzhy/sgbm-benchmark/rk3576-v2.1-sgm-path"))
SRC_DIR = REMOTE_ROOT / "v1.5/source"
BUILD_GPU = REMOTE_ROOT / "build/gpu"
BUILD_FAST = REMOTE_ROOT / "build/gpu-share-ctx"
OUT_DIR = REMOTE_ROOT / "results"
DATA_DIR = Path(os.environ.get("SGM_V21_DATA_DIR", "/home/hzhy/sgbm-benchmark/next-20261123/data-hover35"))
SDK_PREFIX = os.environ.get("SGM_V21_SDK_PREFIX", "/home/hzhy/sgbm-benchmark/sdk-install")
CL_INC = os.environ.get("SGM_V21_CL_INC", "/home/hzhy/sgbm-benchmark/rk3576-v2.0/include")
CL_LIB = os.environ.get("SGM_V21_CL_LIB", "/home/hzhy/sgbm-benchmark/rk3576-v2.0/lib/libOpenCL.so")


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


def read_text(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def sample_telemetry(pid):
    paths = ["/proc/meminfo", f"/proc/{pid}/status", f"/proc/{pid}/smaps_rollup"]
    paths += glob.glob("/sys/class/thermal/thermal_zone*/temp")
    paths += glob.glob("/sys/class/devfreq/*/cur_freq")
    return {p: read_text(p) for p in paths}


def build_target(build_dir: Path, share_ctx: bool):
    build_dir.mkdir(parents=True, exist_ok=True)
    log_path = OUT_DIR / f"build-{build_dir.name}.log"
    with log_path.open("w") as log:
        subprocess.run([
            "cmake", "-S", str(SRC_DIR), "-B", str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_PREFIX_PATH={SDK_PREFIX}",
            f"-DOpenCL_INCLUDE_DIR={CL_INC}",
            f"-DOpenCL_LIBRARY={CL_LIB}",
            "-DSGBM_V14_SHARE_WORKSPACE=ON",
            "-DSGBM_V15_REUSE_GPU_FEATURES=ON",
            "-DSGBM_V15_REUSE_HORIZONTAL_S=ON",
            "-DSGBM_V14_REUSE_BT_SCRATCH=OFF",
            f"-DSGBM_V15_SHARE_CONTEXT={'ON' if share_ctx else 'OFF'}",
            "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
        ], stdout=log, stderr=log, check=True)
        subprocess.run([
            "cmake", "--build", str(build_dir), "-j2",
            "--target", "custom_benchmark", "custom_sgbm_test", "custom_sgbm_neon_test", "sgm_correctness",
        ], stdout=log, stderr=log, check=True)
        subprocess.run(["ctest", "--test-dir", str(build_dir), "--output-on-failure"], stdout=log, stderr=log, check=True)


def run_correctness_gate(extra_env: dict, label: str, full_hover35: bool = False):
    env = {**os.environ, "SGBM_CL_DEVICE": "Mali", **extra_env}
    args = [str(BUILD_FAST / "sgm_correctness")]
    if full_hover35:
        args.append(str(DATA_DIR))
    with (OUT_DIR / f"correctness-{label}.log").open("w") as log:
        subprocess.run(["taskset", "-c", "4-7"] + args, env=env, stdout=log, stderr=log, check=True)


def run_bench(label: str, extra_env: dict, frames: int = 20, warmup: int = 5, tile: int = 32, q4_dir=None):
    cached = OUT_DIR / f"{label}.json"
    if cached.exists():
        old = json.loads(cached.read_text())
        if old.get("exit_code") == 0 and old.get("frames_completed") == frames:
            return old
    env = {
        **os.environ,
        "SGBM_CL_DEVICE": "Mali",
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
    binary = BUILD_GPU / "custom_benchmark"
    cmd = ["taskset", "-c", "4-7", str(binary), str(DATA_DIR), "4", "1", str(warmup), str(frames), "128", "gpu_stream", "3", "0"]
    t0 = time.monotonic()
    started = time.time()
    tele = []
    with (OUT_DIR / f"{label}.csv").open("w") as out, (OUT_DIR / f"{label}.log").open("w") as err:
        p = subprocess.Popen(cmd, env=env, stdout=out, stderr=err)
        while p.poll() is None:
            tele.append({"seconds": time.monotonic() - t0, "values": sample_telemetry(p.pid)})
            time.sleep(0.5)
    wall_s = time.monotonic() - t0
    (OUT_DIR / f"{label}.telemetry.json").write_text(json.dumps(tele))
    lines = (OUT_DIR / f"{label}.csv").read_text().splitlines()
    hdr = next(i for i, x in enumerate(lines) if x.startswith("frame,processing_ms,"))
    ncols = len(lines[hdr].split(","))
    rows = list(csv.DictReader([lines[hdr]] + [x for x in lines[hdr + 1:] if x.split(",")[0].isdigit() and len(x.split(",")) == ncols]))
    if p.returncode != 0 or len(rows) != frames:
        raise RuntimeError(f"{label} failed: rc={p.returncode}, rows={len(rows)}/{frames}")
    metrics = {k: stats([float(r[k]) for r in rows]) for k in rows[0] if k != "frame"}
    p0 = metrics["left_path0"]["mean"] + metrics["right_path0"]["mean"]
    p1 = metrics["left_path1"]["mean"] + metrics["right_path1"]["mean"]
    p2 = metrics["left_path2"]["mean"] + metrics["right_path2"]["mean"]
    doc = {
        "label": label,
        "tile": tile,
        "frames_completed": len(rows),
        "warmup": warmup,
        "sgm_env": extra_env,
        "wall_s": wall_s,
        "start_epoch": started,
        "end_epoch": time.time(),
        "exit_code": p.returncode,
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "summary": {
            "processing_mean_ms": metrics["processing_ms"]["mean"],
            "processing_p95_ms": metrics["processing_ms"]["p95"],
            "cpu_mean_ms": metrics["cpu_ms"]["mean"],
            "sgm_total_ms": p0 + p1 + p2,
            "path0_lr_ms": p0,
            "path1_rl_ms": p1,
            "path2_ud_ms": p2,
            "device_mib": max(metrics["left_device_bytes"]["mean"], metrics["right_device_bytes"]["mean"]) / (1024 ** 2),
            "launches": metrics["left_launches"]["mean"] + metrics["right_launches"]["mean"],
        },
        "metrics": metrics,
    }
    cached.write_text(json.dumps(doc, indent=2))
    print(f"{label:32s} proc={doc['summary']['processing_mean_ms']:.3f} SGM={doc['summary']['sgm_total_ms']:.3f} "
          f"(L->R={p0:.3f}, R->L={p1:.3f}, U->D={p2:.3f}) cpu={doc['summary']['cpu_mean_ms']:.3f}", flush=True)
    return doc


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_target(BUILD_GPU, share_ctx=False)
    build_target(BUILD_FAST, share_ctx=True)

    # Gate 1: small synthetic + D128 narrow/wide + streaming tile=5 correctness before timing
    for tag, env in [
        ("m1-wg8", {"SGBM_SGM_MODE": "1", "SGBM_SGM_WG": "8", "SGBM_CORRECTNESS_STREAMING": "1", "SGBM_STREAM_TILE": "5"}),
        ("m2-b2", {"SGBM_SGM_MODE": "2", "SGBM_SGM_WG": "8", "SGBM_CORRECTNESS_STREAMING": "1", "SGBM_STREAM_TILE": "5"}),
        ("m3-b3", {"SGBM_SGM_MODE": "3", "SGBM_SGM_WG": "8", "SGBM_CORRECTNESS_STREAMING": "1", "SGBM_STREAM_TILE": "5"}),
        ("m4-sub8", {"SGBM_SGM_MODE": "4", "SGBM_SGM_SUB_WG": "8", "SGBM_SGM_WG": "16", "SGBM_SGM_ROLLING_MIN": "1", "SGBM_CORRECTNESS_STREAMING": "1", "SGBM_STREAM_TILE": "5"}),
        ("bidir-h", {"SGBM_SGM_BIDIR_H": "1", "SGBM_SGM_WG_H0": "16", "SGBM_SGM_MODE_V": "4", "SGBM_SGM_SUB_WG_V": "8", "SGBM_SGM_WG_V": "16", "SGBM_SGM_ROLLING_MIN": "1", "SGBM_CORRECTNESS_STREAMING": "1", "SGBM_STREAM_TILE": "5"}),
    ]:
        run_correctness_gate(env, tag, full_hover35=False)

    # Golden Q4/LR/depth from baseline B1
    q4_dir = OUT_DIR / "q4-golden"
    q4_dir.mkdir(exist_ok=True)
    run_bench("q4-base-b1-t32-wg16", {"SGBM_SGM_MODE": 0, "SGBM_SGM_WG": 16}, frames=35, warmup=0, tile=32, q4_dir=q4_dir)

    candidates = [
        ("base-b1-wg16", {"SGBM_SGM_MODE": 0, "SGBM_SGM_WG": 16}),
        ("expA-b1-wg4", {"SGBM_SGM_MODE": 0, "SGBM_SGM_WG": 4}),
        ("expA-b1-wg8", {"SGBM_SGM_MODE": 0, "SGBM_SGM_WG": 8}),
        ("expA-b1-wg32", {"SGBM_SGM_MODE": 0, "SGBM_SGM_WG": 32}),
        ("expA-b1-wg64", {"SGBM_SGM_MODE": 0, "SGBM_SGM_WG": 64}),
        ("expC-m1-wg8", {"SGBM_SGM_MODE": 1, "SGBM_SGM_WG": 8}),
        ("expC-m1-wg16", {"SGBM_SGM_MODE": 1, "SGBM_SGM_WG": 16}),
        ("expB-b2-scalar-wg8", {"SGBM_SGM_MODE": 2, "SGBM_SGM_WG": 8}),
        ("expB-b3-vec-wg8", {"SGBM_SGM_MODE": 3, "SGBM_SGM_WG": 8}),
        ("expB-b3-vec-wg16", {"SGBM_SGM_MODE": 3, "SGBM_SGM_WG": 16}),
        ("expAB4E-sub4-wg8", {"SGBM_SGM_MODE": 4, "SGBM_SGM_SUB_WG": 4, "SGBM_SGM_WG": 8}),
        ("expAB4E-sub4-wg16", {"SGBM_SGM_MODE": 4, "SGBM_SGM_SUB_WG": 4, "SGBM_SGM_WG": 16}),
        ("expAB4E-sub8-wg8", {"SGBM_SGM_MODE": 4, "SGBM_SGM_SUB_WG": 8, "SGBM_SGM_WG": 8}),
        ("expAB4E-sub8-wg16", {"SGBM_SGM_MODE": 4, "SGBM_SGM_SUB_WG": 8, "SGBM_SGM_WG": 16}),
        ("expAB4E-sub8-wg32", {"SGBM_SGM_MODE": 4, "SGBM_SGM_SUB_WG": 8, "SGBM_SGM_WG": 32}),
        ("expAB4E-sub16-wg16", {"SGBM_SGM_MODE": 4, "SGBM_SGM_SUB_WG": 16, "SGBM_SGM_WG": 16}),
        ("expAB4E-sub16-wg32", {"SGBM_SGM_MODE": 4, "SGBM_SGM_SUB_WG": 16, "SGBM_SGM_WG": 32}),
        ("expAB4E-sub32-wg32", {"SGBM_SGM_MODE": 4, "SGBM_SGM_SUB_WG": 32, "SGBM_SGM_WG": 32}),
        ("expE-sub8-wg16-rmin", {"SGBM_SGM_MODE": 4, "SGBM_SGM_SUB_WG": 8, "SGBM_SGM_WG": 16, "SGBM_SGM_ROLLING_MIN": 1}),
        ("expDE-bidir-wg16-vsub8", {"SGBM_SGM_BIDIR_H": 1, "SGBM_SGM_WG_H0": 16, "SGBM_SGM_MODE_V": 4, "SGBM_SGM_SUB_WG_V": 8, "SGBM_SGM_WG_V": 16, "SGBM_SGM_ROLLING_MIN": 1}),
        ("expDE-bidir-wg32-vsub8", {"SGBM_SGM_BIDIR_H": 1, "SGBM_SGM_WG_H0": 32, "SGBM_SGM_MODE_V": 4, "SGBM_SGM_SUB_WG_V": 8, "SGBM_SGM_WG_V": 16, "SGBM_SGM_ROLLING_MIN": 1}),
        ("expD-hsub8-vwivec", {"SGBM_SGM_MODE_H0": 4, "SGBM_SGM_SUB_WG_H0": 8, "SGBM_SGM_WG_H0": 16, "SGBM_SGM_MODE_H1": 4, "SGBM_SGM_SUB_WG_H1": 8, "SGBM_SGM_WG_H1": 16, "SGBM_SGM_MODE_V": 3, "SGBM_SGM_WG_V": 8}),
    ]
    short_docs = [run_bench(f"short-{name}", env, frames=20, warmup=5, tile=32) for name, env in candidates]

    # Pick best per-direction combination automatically from measured short runs + top overall
    best_overall = min(short_docs[1:], key=lambda d: d["summary"]["sgm_total_ms"])
    best_env = best_overall["sgm_env"]

    # Full 35-pair Q4/LR/depth + intermediate Lr/min/S verification on best candidate
    run_bench("q4-best-candidate", best_env, frames=35, warmup=0, tile=32, q4_dir=q4_dir)
    run_correctness_gate({**{k: str(v) for k, v in best_env.items()}, "SGBM_CORRECTNESS_STREAMING": "1", "SGBM_STREAM_TILE": "32"}, "best-hover35-stream32", full_hover35=True)

    # Interleaved A/B + 70-frame formal re-measurement (T32 and optional T64 check)
    formal_base = run_bench("formal70-base-b1-t32-wg16", {"SGBM_SGM_MODE": 0, "SGBM_SGM_WG": 16}, frames=70, warmup=5, tile=32)
    formal_best = run_bench("formal70-best-t32", best_env, frames=70, warmup=5, tile=32)
    formal_best_t64 = run_bench("short20-best-t64", best_env, frames=20, warmup=5, tile=64)

    (OUT_DIR / "AI2_RK3576_SUMMARY.json").write_text(json.dumps({
        "short_screen": short_docs,
        "best_short": best_overall["label"],
        "formal70_base": formal_base["summary"],
        "formal70_best": formal_best["summary"],
        "short20_best_t64": formal_best_t64["summary"],
    }, indent=2))


if __name__ == "__main__":
    main()
