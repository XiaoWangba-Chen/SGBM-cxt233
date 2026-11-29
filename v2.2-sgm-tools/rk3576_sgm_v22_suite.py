#!/usr/bin/env python3
"""RK3576 isolated build, correctness gate, 5+20 screen, 5+70 formal, and 50+525 retest suite for AI 2 V2.2."""
import csv
import glob
import json
import os
from pathlib import Path
import subprocess
import time

REMOTE_ROOT = Path(os.environ.get("SGM_V22_BOARD_ROOT", "/home/hzhy/sgbm-benchmark/rk3576-v2.2-sgm-fusion"))
SRC_DIR = REMOTE_ROOT / "v1.5/source"
BUILD_GPU = REMOTE_ROOT / "build/gpu"
BUILD_FAST = REMOTE_ROOT / "build/gpu-share-ctx"
OUT_DIR = REMOTE_ROOT / "results"
DATA_DIR = Path(os.environ.get("SGM_V22_DATA_DIR", "/home/hzhy/sgbm-benchmark/next-20261123/data-hover35"))
SDK_PREFIX = os.environ.get("SGM_V22_SDK_PREFIX", "/home/hzhy/sgbm-benchmark/sdk-install")
CL_INC = os.environ.get("SGM_V22_CL_INC", "/home/hzhy/sgbm-benchmark/rk3576-v2.0/include")
CL_LIB = os.environ.get("SGM_V22_CL_LIB", "/home/hzhy/sgbm-benchmark/rk3576-v2.0/lib/libOpenCL.so")


def stats(vals):
    s = sorted(vals)
    def q(p):
        f = (len(s) - 1) * p
        lo, hi = int(f), min(int(f) + 1, len(s) - 1)
        return s[lo] + (s[hi] - s[lo]) * (f - lo)
    return {"mean": sum(s) / len(s), "p50": q(0.5), "p95": q(0.95), "min": s[0], "max": s[-1]}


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
        ], stdout=log, stderr=log, check=True)
        subprocess.run([
            "cmake", "--build", str(build_dir), "-j2",
            "--target", "custom_benchmark", "custom_sgbm_test", "custom_sgbm_neon_test", "sgm_correctness",
        ], stdout=log, stderr=log, check=True)
        subprocess.run(["ctest", "--test-dir", str(build_dir), "--output-on-failure"], stdout=log, stderr=log, check=True)


def run_correctness_gate(extra_env: dict, label: str, full_hover35: bool = False):
    env = {**os.environ, "SGBM_CL_DEVICE": "Mali", **{k: str(v) for k, v in extra_env.items()}}
    args = [str(BUILD_FAST / "sgm_correctness")]
    if full_hover35:
        args.append(str(DATA_DIR))
    with (OUT_DIR / f"correctness-{label}.log").open("w") as log:
        subprocess.run(["taskset", "-c", "4-7"] + args, env=env, stdout=log, stderr=log, check=True)


def run_bench(label: str, extra_env: dict, frames: int = 20, warmup: int = 5, tile: int = 32, prof: bool = True, q4_dir=None):
    env = {
        **os.environ,
        "SGBM_CL_DEVICE": "Mali",
        "SGBM_STREAM_TILE": str(tile),
        "SGBM_CL_WG": "16",
        "SGBM_CL_LAYOUT": "4",
        "SGBM_STREAM_RING": "0",
        "OPENBLAS_NUM_THREADS": "1",
        **{k: str(v) for k, v in extra_env.items()},
    }
    if prof:
        env["SGBM_PROFILE"] = "1"
        env["SGBM_TIMELINE_TRACE"] = "1"
    else:
        env.pop("SGBM_PROFILE", None)
    if q4_dir is not None:
        env["SGBM_Q4_DIR"] = str(q4_dir)
    cmd = ["taskset", "-c", "4-7", str(BUILD_GPU / "custom_benchmark"), str(DATA_DIR), "4", "1", str(warmup), str(frames), "128", "gpu_stream", "3", "0"]
    t0 = time.monotonic()
    with (OUT_DIR / f"{label}.csv").open("w") as out, (OUT_DIR / f"{label}.log").open("w") as err:
        subprocess.run(cmd, env=env, stdout=out, stderr=err, check=True)
    wall_s = time.monotonic() - t0
    lines = (OUT_DIR / f"{label}.csv").read_text().splitlines()
    hdr = next(i for i, x in enumerate(lines) if x.startswith("frame,processing_ms,"))
    ncols = len(lines[hdr].split(","))
    rows = list(csv.DictReader([lines[hdr]] + [x for x in lines[hdr + 1:] if x.split(",")[0].isdigit() and len(x.split(",")) == ncols]))
    col = lambda k: [float(r[k]) for r in rows]
    pair_mean = lambda k: (sum(col("left_" + k)) + sum(col("right_" + k))) / len(rows)
    sgm = (pair_mean("path0") + pair_mean("path1") + pair_mean("path2")) if prof else 0.0
    wta = pair_mean("wta_gpu") if prof else 0.0
    rec = {
        "label": label, "tile": tile, "frames": frames, "warmup": warmup, "profile": prof, "wall_s": wall_s,
        "processing_ms": stats(col("processing_ms")), "cpu_ms": stats(col("cpu_ms")),
        "sgm_ms": sgm, "wta_ms": wta, "sgm_plus_wta_ms": sgm + wta,
        "launches": pair_mean("launches") if prof else 0.0,
        "device_mib": max(sum(col("left_device_bytes")), sum(col("right_device_bytes"))) / len(rows) / (1024 ** 2) if prof else 0.0,
    }
    (OUT_DIR / f"{label}.json").write_text(json.dumps(rec, indent=2))
    return rec


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_target(BUILD_GPU, share_ctx=False)
    build_target(BUILD_FAST, share_ctx=True)
    cand_a = {"SGBM_SGM_MODE": 4, "SGBM_SGM_SUB_WG": 8, "SGBM_SGM_WG": 16, "SGBM_SGM_ROLLING_MIN": 1, "SGBM_SGM_COALESCED_SUB8": 1, "SGBM_SGM_HOST_OPT": 1}
    cand_b = {"SGBM_SGM_MODE": 4, "SGBM_SGM_SUB_WG": 16, "SGBM_SGM_WG": 32, "SGBM_SGM_ROLLING_MIN": 1, "SGBM_SGM_HOST_OPT": 1}
    cand_c = {"SGBM_SGM_BIDIR_H": 1, "SGBM_SGM_WG_H0": 32, "SGBM_SGM_MODE_V": 4, "SGBM_SGM_SUB_WG_V": 8, "SGBM_SGM_WG_V": 16, "SGBM_SGM_ROLLING_MIN": 1, "SGBM_SGM_COALESCED_SUB8": 1, "SGBM_SGM_HOST_OPT": 1}
    for tag, cfg in [("A1-Sub8", {**cand_a, "SGBM_SGM_FUSE_WTA": 1}), ("A1-Sub16", {**cand_b, "SGBM_SGM_FUSE_WTA": 1}), ("A2-GrpSlim", {**cand_c, "SGBM_SGM_FUSE_WTA": 2}), ("A3-Hybrid", {**cand_c, "SGBM_SGM_FUSE_WTA": 3})]:
        run_correctness_gate({**cfg, "SGBM_CORRECTNESS_STREAMING": 1, "SGBM_STREAM_TILE": 5}, tag)
    screen = [
        run_bench("screen20-B1-T32", {"SGBM_SGM_MODE": 0, "SGBM_SGM_WG": 16}, 20, 5, 32),
        run_bench("screen20-CandA-A1-T32", {**cand_a, "SGBM_SGM_FUSE_WTA": 1}, 20, 5, 32),
        run_bench("screen20-CandA-A2-T32", {**cand_a, "SGBM_SGM_FUSE_WTA": 2}, 20, 5, 32),
        run_bench("screen20-CandB-A1-T32", {**cand_b, "SGBM_SGM_FUSE_WTA": 1}, 20, 5, 32),
        run_bench("screen20-CandC-A1-T32", {**cand_c, "SGBM_SGM_FUSE_WTA": 1}, 20, 5, 32),
        run_bench("screen20-CandC-A1-T64", {**cand_c, "SGBM_SGM_FUSE_WTA": 1}, 20, 5, 64),
    ]
    winner = min(screen[1:], key=lambda x: x["processing_ms"]["p50"])
    formal70 = [
        run_bench("formal70-B1-T32", {"SGBM_SGM_MODE": 0, "SGBM_SGM_WG": 16}, 70, 5, 32),
        run_bench("formal70-CandA-A1-T32", {**cand_a, "SGBM_SGM_FUSE_WTA": 1}, 70, 5, 32),
        run_bench("formal70-CandB-A1-T32", {**cand_b, "SGBM_SGM_FUSE_WTA": 1}, 70, 5, 32),
        run_bench("formal70-CandC-A1-T32", {**cand_c, "SGBM_SGM_FUSE_WTA": 1}, 70, 5, 32),
        run_bench("formal70-CandC-A1-T64", {**cand_c, "SGBM_SGM_FUSE_WTA": 1}, 70, 5, 64),
    ]
    (OUT_DIR / "AI2_V22_RK3576_SUMMARY.json").write_text(json.dumps({"screen": screen, "winner": winner, "formal70": formal70}, indent=2))


if __name__ == "__main__":
    main()
