#!/usr/bin/env python3
"""Core utilities for V2.4 AI2 independent acceptance, paired ABBA benchmarking,
verified-PID resource/smaps profiling, golden integrity checks, and lock management.

All paths resolve dynamically from the current worktree. Never connects to RK3576 or SSH.
"""
from __future__ import annotations

import csv
import fcntl
import glob
import hashlib
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
ROOT = TOOLS_DIR.parent
V23_TOOLS_DIR = ROOT / "v2.3-tools"
BUILD_V24 = ROOT / "experiment-build/host-v24"
BUILD_AI2 = ROOT / "experiment-build/host-v24-ai2"
BUILD_V23_REF = ROOT / "experiment-build/host-v23-ref"
OUT_DEFAULT = ROOT / "experiment-build/v2.4-ai2-results"
CANONICAL_MANIFEST_PATH = TOOLS_DIR / "golden_manifest_v23_scalar.json"
DEFAULT_DATA_DIR = Path("/home/cxt/SB/zjl_uav/sgbm-benchmark-v2.0/next-20261123/data-hover35")
DEFAULT_GOLDEN_SRC = Path(
    "/home/cxt/SB/zjl_uav/sgbm-benchmark-v2.3-integrated/experiment-build/v2.3-results/correctness/depth-golden-scalar"
)
LOCK_PATH = Path("/tmp/sgbm-local-benchmark.lock")

NV_CACHE = Path("/tmp/v24-ai2-nv-cache")
NV_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("CUDA_CACHE_PATH", str(NV_CACHE))
os.environ.setdefault("CUDA_CACHE_MAXSIZE", "268435456")

# Canonical GPU presets (kept identical to V2.3/V2.4 definitions)
GPU_PRESETS: dict[str, dict[str, str]] = {
    "J8": {
        "AI1_BT_BLOCK_REGISTER_X": "16",
        "AI1_BLOCK_SLIDE_Y": "4",
        "AI1_WTA_COOP_LANES": "4",
        "SGBM_SGM_BIDIR_H": "1",
        "SGBM_SGM_WG_H0": "32",
        "SGBM_SGM_MODE_V": "4",
        "SGBM_SGM_SUB_WG_V": "8",
        "SGBM_SGM_WG_V": "16",
        "SGBM_SGM_ROLLING_MIN": "1",
        "SGBM_SGM_COALESCED_SUB8": "1",
        "SGBM_SGM_PREFETCH_C": "2",
        "SGBM_SGM_HOST_OPT": "1",
        "SGBM_SGM_FUSE_WTA": "1",
        "SGBM_OMIT_BT_SCRATCH": "1",
    },
    "J5": {
        "AI1_BT_BLOCK_REGISTER_X": "16",
        "AI1_BLOCK_SLIDE_Y": "4",
        "AI1_WTA_COOP_LANES": "4",
        "SGBM_SGM_BIDIR_H": "1",
        "SGBM_SGM_WG_H0": "32",
        "SGBM_SGM_MODE_V": "4",
        "SGBM_SGM_SUB_WG_V": "8",
        "SGBM_SGM_WG_V": "16",
        "SGBM_SGM_ROLLING_MIN": "1",
        "SGBM_SGM_COALESCED_SUB8": "1",
        "SGBM_SGM_PREFETCH_C": "2",
        "SGBM_SGM_HOST_OPT": "1",
        "SGBM_SGM_FUSE_WTA": "2",
        "SGBM_OMIT_BT_SCRATCH": "0",
    },
    "J5_GUARD_CHECK": {
        # Requests OMIT_BT_SCRATCH=1 under FUSE_WTA=2 to verify consumer guard forces bt_scratch_=1!
        "AI1_BT_BLOCK_REGISTER_X": "16",
        "AI1_BLOCK_SLIDE_Y": "4",
        "AI1_WTA_COOP_LANES": "4",
        "SGBM_SGM_BIDIR_H": "1",
        "SGBM_SGM_WG_H0": "32",
        "SGBM_SGM_MODE_V": "4",
        "SGBM_SGM_SUB_WG_V": "8",
        "SGBM_SGM_WG_V": "16",
        "SGBM_SGM_ROLLING_MIN": "1",
        "SGBM_SGM_COALESCED_SUB8": "1",
        "SGBM_SGM_PREFETCH_C": "2",
        "SGBM_SGM_HOST_OPT": "1",
        "SGBM_SGM_FUSE_WTA": "2",
        "SGBM_OMIT_BT_SCRATCH": "1",
    },
}

VARIANTS: dict[str, tuple[int, int]] = {
    "P0": (0, 0),
    "P1": (1, 0),
    "P2": (0, 1),
    "P3": (1, 1),
}

REQUIRED_ACCEPTANCE_COVERAGE = [
    "existing_gpu_matrix",
    "gpu_fault_injection_and_transfer_drain",
    "worker_fault_injection_with_gpu_adapter",
    "overlap_adapter_resolution_and_lifecycle_changes",
    "original_v23_binary_crosscheck",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def percentile_linear(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    f = (len(s) - 1) * q
    lo = int(f)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (f - lo)


def stat_dict(vals: list[float]) -> dict[str, Any] | None:
    if not vals:
        return None
    return {
        "count": len(vals),
        "mean": sum(vals) / len(vals),
        "p50": percentile_linear(vals, 0.50),
        "p95": percentile_linear(vals, 0.95),
        "p99": percentile_linear(vals, 0.99),
        "min": min(vals),
        "max": max(vals),
    }


def clean_env() -> dict[str, str]:
    return {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("SGBM_", "AI1_", "V24_"))
    }


def build_gpu_env(
    device: str,
    variant: str,
    profile: int = 0,
    tile: int = 32,
    ring: int = 1,
    wg: int = 16,
    preset: str = "J8",
    extra_env: dict[str, str] | None = None,
) -> dict[str, str]:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")
    if preset not in GPU_PRESETS:
        raise ValueError(f"Unknown GPU preset: {preset}")
    opt, overlap = VARIANTS[variant]
    env = {
        **clean_env(),
        **GPU_PRESETS[preset],
        "SGBM_CL_DEVICE": device,
        "SGBM_STREAM_TILE": str(tile),
        "SGBM_STREAM_RING": str(int(bool(ring))),
        "SGBM_CL_WG": str(wg),
        "SGBM_CL_LAYOUT": "4",
        "SGBM_CONFIG_TRACE": "1",
        "SGBM_PROFILE": str(int(bool(profile))),
        "V24_SPECKLE_OPT": str(opt),
        "V24_CPU_GPU_OVERLAP": str(overlap),
        "OPENBLAS_NUM_THREADS": "1",
    }
    if profile:
        env["SGBM_TIMELINE_TRACE"] = "1"
    if extra_env:
        env.update({k: str(v) for k, v in extra_env.items()})
    return env


def config_tuple_key(
    device: str,
    preset: str,
    tile: int,
    ring: int,
    wg: int,
    variant: str,
) -> str:
    return f"{device}|preset={preset}|T={tile}|R={int(bool(ring))}|WG={wg}|{variant}"


def _pid_namespace_id() -> str:
    try:
        return os.readlink("/proc/self/ns/pid")
    except OSError:
        return "unknown"


def _ancestor_pids() -> set[int]:
    ancestors: set[int] = set()
    cur = os.getpid()
    for _ in range(64):
        if cur <= 0 or cur in ancestors:
            break
        ancestors.add(cur)
        try:
            st = Path(f"/proc/{cur}/status").read_text()
            m = re.search(r"^PPid:\s+(\d+)", st, re.MULTILINE)
            if not m:
                break
            cur = int(m.group(1))
        except OSError:
            break
    return ancestors


class BenchmarkLock:
    """Re-entrant exclusive flock around /tmp/sgbm-local-benchmark.lock.

    1. Re-entrant inside the same Python process so an ABBA block holds the GPU
       lock continuously across all 4 legs while inner execute() calls do not self-lock.
    2. Detects ancestor-process lock ownership in the same PID namespace to fail fast
       instead of hanging if an outer wrapper script already holds the same flock.
    """

    ENV_MARKER = "AI2_BENCHMARK_LOCK_OWNER"

    def __init__(self, path: Path = LOCK_PATH):
        self.path = path
        self._depth = 0
        self._fh = None
        self._prev_env: str | None = None
        self.last_wait_s = 0.0

    def __enter__(self) -> "BenchmarkLock":
        if self._depth > 0:
            self._depth += 1
            self.last_wait_s = 0.0
            return self

        ns = _pid_namespace_id()
        ancestors = _ancestor_pids()
        env_owner = os.environ.get(self.ENV_MARKER, "")
        if env_owner:
            parts = env_owner.split(":", 1)
            if len(parts) == 2 and parts[0] == ns and parts[1].isdigit():
                if int(parts[1]) in ancestors:
                    raise RuntimeError(
                        f"Self-deadlock prevented: ancestor PID {parts[1]} in {ns} already holds {self.path}. "
                        f"Do not wrap runner in an outer flock on {self.path}."
                    )

        os.umask(0)
        self.path.touch(exist_ok=True)
        try:
            self.path.chmod(0o666)
        except OSError:
            pass

        fh = self.path.open("a+")
        t0 = time.monotonic()
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            # Check if lock file records an ancestor PID in our same PID namespace
            try:
                fh.seek(0)
                info = json.loads(fh.read() or "{}")
                if info.get("pid_ns") == ns and int(info.get("pid", -1)) in ancestors:
                    fh.close()
                    raise RuntimeError(
                        f"Self-deadlock prevented: ancestor PID {info.get('pid')} holds {self.path}."
                    )
            except (ValueError, OSError):
                pass
            print(f"[LOCK] Waiting for exclusive {self.path} ...", flush=True)
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)

        self.last_wait_s = time.monotonic() - t0
        try:
            fh.seek(0)
            fh.truncate()
            fh.write(
                json.dumps(
                    {
                        "pid_ns": ns,
                        "pid": os.getpid(),
                        "acquired_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    }
                )
                + "\n"
            )
            fh.flush()
        except OSError:
            pass

        self._fh = fh
        self._prev_env = os.environ.get(self.ENV_MARKER)
        os.environ[self.ENV_MARKER] = f"{ns}:{os.getpid()}"
        self._depth = 1
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._depth <= 0:
            return
        self._depth -= 1
        if self._depth == 0 and self._fh is not None:
            if self._prev_env is None:
                os.environ.pop(self.ENV_MARKER, None)
            else:
                os.environ[self.ENV_MARKER] = self._prev_env
            try:
                self._fh.seek(0)
                self._fh.truncate()
                self._fh.flush()
            except OSError:
                pass
            try:
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
            finally:
                self._fh.close()
                self._fh = None


GLOBAL_LOCK = BenchmarkLock(LOCK_PATH)


def git_worktree_identity(repo_root: Path = ROOT) -> dict[str, Any]:
    def g(*args: str) -> str:
        return subprocess.check_output(
            ["git", "-C", str(repo_root), *args], text=True
        ).rstrip("\r\n")

    head = g("rev-parse", "HEAD")
    branch = g("branch", "--show-current")
    status_lines = [l for l in g("status", "--porcelain").splitlines() if l.strip()]

    # Allowed AI2 tool/doc paths vs forbidden production paths
    allowed_prefixes = (
        "v2.4-tools/",
        "v2.4-ai2-tools/",
        "AI2_V24/",
        "AI2_V24_",
    )
    prod_dirty = []
    tool_dirty = []
    for line in status_lines:
        rel = line[3:].strip()
        if " -> " in rel:
            rel = rel.split(" -> ", 1)[1].strip()
        if rel.startswith(allowed_prefixes):
            tool_dirty.append(line)
        else:
            prod_dirty.append(line)

    src_root = repo_root / "v1.5/source"
    prod_sources: dict[str, str] = {}
    for p in sorted(src_root.rglob("*")):
        if p.is_file():
            rel = str(p.relative_to(repo_root))
            prod_sources[rel] = sha256_file(p)
    if (repo_root / "calibration.hpp").is_file():
        prod_sources["calibration.hpp"] = sha256_file(repo_root / "calibration.hpp")

    kernels = {
        k: prod_sources[k]
        for k in ("v1.5/source/cost.cl", "v1.5/source/sgm.cl")
        if k in prod_sources
    }

    return {
        "worktree_root": str(repo_root.resolve()),
        "git_head": head,
        "git_branch": branch,
        "git_status_porcelain": status_lines,
        "production_dirty_entries": prod_dirty,
        "production_clean": len(prod_dirty) == 0,
        "tool_dirty_entries": tool_dirty,
        "kernels_sha256": kernels,
        "cmake_lists_sha256": prod_sources.get("v1.5/source/CMakeLists.txt"),
        "production_sources_sha256": prod_sources,
    }


def parse_cmake_cache(build_dir: Path) -> dict[str, str]:
    cache_file = build_dir / "CMakeCache.txt"
    if not cache_file.is_file():
        return {}
    wanted_prefixes = (
        "CMAKE_BUILD_TYPE:",
        "CMAKE_CXX_COMPILER:",
        "CMAKE_CXX_FLAGS:",
        "CMAKE_CXX_FLAGS_RELEASE:",
        "SGBM_",
        "SGM_",
        "uav_nav_DIR:",
    )
    out: dict[str, str] = {}
    for line in cache_file.read_text(errors="replace").splitlines():
        if not line or line.startswith(("#", "//")):
            continue
        if any(line.startswith(p) for p in wanted_prefixes) and "=" in line:
            k, v = line.split("=", 1)
            out[k] = v
    return out


def collect_target_hashes(build_dir: Path) -> dict[str, dict[str, Any]]:
    if not build_dir.is_dir():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for p in sorted(build_dir.iterdir()):
        if p.is_file() and os.access(p, os.X_OK) and not p.name.endswith((".sh", ".py", ".cmake")):
            rp = p.resolve()
            out[p.name] = {
                "resolved_path": str(rp),
                "bytes": rp.stat().st_size,
                "sha256": sha256_file(rp),
            }
    return out


def load_canonical_manifest() -> dict[str, Any]:
    if not CANONICAL_MANIFEST_PATH.is_file():
        raise RuntimeError(f"Missing canonical golden/dataset manifest: {CANONICAL_MANIFEST_PATH}")
    return json.loads(CANONICAL_MANIFEST_PATH.read_text())


def verify_dataset_integrity(data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, Any]:
    manifest = load_canonical_manifest()["dataset_files"]
    if not data_dir.is_dir():
        raise RuntimeError(f"Dataset directory missing: {data_dir}")
    checked = 0
    for rel, expected in manifest.items():
        fp = data_dir / rel
        if not fp.is_file():
            raise RuntimeError(f"Dataset file missing: {fp}")
        actual_bytes = fp.stat().st_size
        actual_sha = sha256_file(fp)
        if actual_bytes != expected["bytes"] or actual_sha != expected["sha256"]:
            raise RuntimeError(
                f"Dataset integrity mismatch for {fp}: got {actual_sha} ({actual_bytes}B), "
                f"expected {expected['sha256']} ({expected['bytes']}B)"
            )
        checked += 1
    return {
        "dataset_dir": str(data_dir.resolve()),
        "verified_files": checked,
        "manifest_sha256": sha256_file(CANONICAL_MANIFEST_PATH),
    }


def verify_golden_directory(gold_dir: Path) -> dict[str, dict[str, Any]]:
    """Verify exact 140 expected filenames, byte lengths, and canonical SHA256s.
    Never creates or modifies files.
    """
    expected_files: dict[str, dict[str, Any]] = load_canonical_manifest()["golden_files"]
    if not gold_dir.is_dir():
        raise RuntimeError(
            f"Golden directory does not exist: {gold_dir} (auto-generation is strictly forbidden)"
        )
    actual_entries = {p.name: p for p in gold_dir.iterdir() if not p.name.startswith(".")}
    missing = sorted(set(expected_files) - set(actual_entries))
    extra = sorted(set(actual_entries) - set(expected_files))
    if missing or extra or len(actual_entries) != 140:
        raise RuntimeError(
            f"Golden filename set mismatch in {gold_dir}: count={len(actual_entries)}, "
            f"missing={missing[:5]}, extra={extra[:5]}"
        )
    snapshot: dict[str, dict[str, Any]] = {}
    for name, exp in sorted(expected_files.items()):
        p = actual_entries[name]
        if not p.is_file():
            raise RuntimeError(f"Golden entry is not a regular file: {p}")
        st = p.stat()
        digest = sha256_file(p)
        if st.st_size != exp["bytes"] or digest != exp["sha256"]:
            raise RuntimeError(
                f"Golden content mismatch in {p}: sha256={digest} (expected {exp['sha256']})"
            )
        snapshot[name] = {
            "bytes": st.st_size,
            "sha256": digest,
            "mtime_ns": st.st_mtime_ns,
        }
    return snapshot


def prepare_readonly_golden_copy(dest_dir: Path, src_dir: Path = DEFAULT_GOLDEN_SRC) -> dict[str, dict[str, Any]]:
    """Validate canonical source golden, copy into dest_dir if not yet present,
    lock permissions to read-only (0444 files, 0555 dir) so missing-file auto-creation
    or accidental overwrite fails at the OS level, and verify every file hash.
    """
    verify_golden_directory(src_dir)
    if dest_dir.exists():
        snap = verify_golden_directory(dest_dir)
        return snap
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = dest_dir.parent / f".golden-staging-{os.getpid()}-{time.time_ns()}"
    shutil.copytree(src_dir, tmp_dir)
    for f in tmp_dir.iterdir():
        f.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    tmp_dir.chmod(stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
    tmp_dir.rename(dest_dir)
    return verify_golden_directory(dest_dir)


def assert_golden_unchanged(gold_dir: Path, before_snapshot: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    after_snapshot = verify_golden_directory(gold_dir)
    for name, b in before_snapshot.items():
        a = after_snapshot[name]
        if a["sha256"] != b["sha256"] or a["bytes"] != b["bytes"] or a["mtime_ns"] != b["mtime_ns"]:
            raise RuntimeError(f"Golden file mutated or touched during run: {name}")
    return after_snapshot


def read_cpu_stat_totals() -> tuple[int, int] | None:
    try:
        first = Path("/proc/stat").read_text().splitlines()[0].split()
        if first[0] != "cpu":
            return None
        vals = [int(x) for x in first[1:]]
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
        total = sum(vals)
        return total, idle
    except (OSError, ValueError, IndexError):
        return None


def check_competing_processes() -> dict[str, Any]:
    """Inspect visible processes, open GPU device descriptors, and NVIDIA GPU clients.
    Never claims absolute absence of host contention from a narrow process-name list alone.
    """
    my_pid = os.getpid()
    sgbm_names = {
        "custom_benchmark",
        "sgbm_benchmark",
        "ai2_fixed_rate_benchmark",
        "sgm_correctness",
        "opencl_sweep",
        "opencl_correctness",
        "wta_correctness",
        "feature_correctness",
        "v23_buffer_switch_test",
        "ai1_gpu_safety",
        "ai1_adapter_safety",
        "ai1_worker_safety",
        "sgm_micro",
    }
    sgbm_collisions = []
    top_cpu = []
    try:
        out = subprocess.check_output(
            ["ps", "-eo", "pid,user,comm,pcpu,rss,args", "--sort=-pcpu"], text=True, timeout=5
        )
        for idx, line in enumerate(out.splitlines()[1:]):
            parts = line.strip().split(None, 5)
            if len(parts) < 6:
                continue
            pid = int(parts[0])
            if pid == my_pid:
                continue
            comm = parts[2]
            pcpu = float(parts[3]) if parts[3].replace(".", "", 1).isdigit() else 0.0
            rss_kib = int(parts[4]) if parts[4].isdigit() else 0
            if comm in sgbm_names:
                sgbm_collisions.append({"pid": pid, "comm": comm, "args": parts[5][:160]})
            if idx < 12 and pcpu > 0.0:
                top_cpu.append(
                    {"pid": pid, "user": parts[1], "comm": comm, "pcpu": pcpu, "rss_kib": rss_kib}
                )
    except Exception as exc:
        top_cpu.append({"ps_error": str(exc)})

    # Scan accessible /proc/*/fd for /dev/dri/* and /dev/nvidia*
    gpu_fd_holders = []
    unreadable_proc_fds = 0
    for proc_dir in glob.glob("/proc/[0-9]*"):
        pid_str = os.path.basename(proc_dir)
        if not pid_str.isdigit() or int(pid_str) == my_pid:
            continue
        fd_dir = Path(proc_dir) / "fd"
        try:
            devs = set()
            for entry in os.scandir(fd_dir):
                try:
                    target = os.readlink(entry.path)
                    if target.startswith(("/dev/dri/", "/dev/nvidia")):
                        devs.add(target)
                except OSError:
                    pass
            if devs:
                comm = ""
                try:
                    comm = (Path(proc_dir) / "comm").read_text().strip()
                except OSError:
                    pass
                gpu_fd_holders.append({"pid": int(pid_str), "comm": comm, "devices": sorted(devs)})
        except PermissionError:
            unreadable_proc_fds += 1
        except OSError:
            pass

    nvidia_clients = []
    try:
        nv_apps = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        ).strip()
        for line in nv_apps.splitlines():
            if line.strip():
                nvidia_clients.append({"type": "compute", "raw": line.strip()})
    except Exception:
        pass

    loadavg = ""
    try:
        loadavg = Path("/proc/loadavg").read_text().strip()
    except OSError:
        pass

    pid1 = ""
    try:
        pid1 = Path("/proc/1/comm").read_text().strip()
    except OSError:
        pass

    return {
        "pid_namespace": _pid_namespace_id(),
        "pid1_comm": pid1,
        "ps_visibility_scope": "host_global" if pid1 == "systemd" else "pid_namespace_local",
        "loadavg": loadavg,
        "sgbm_collisions": sgbm_collisions,
        "top_cpu_processes": top_cpu,
        "accessible_gpu_fd_holders": gpu_fd_holders,
        "unreadable_other_uid_proc_fds": unreadable_proc_fds,
        "nvidia_compute_apps": nvidia_clients,
    }


def sample_host_telemetry() -> dict[str, Any]:
    tel: dict[str, Any] = {}
    try:
        tel["loadavg"] = Path("/proc/loadavg").read_text().strip().split()[:3]
    except OSError:
        pass

    freqs_all = []
    freqs_pcore = []
    for p in sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq")):
        try:
            m = re.search(r"/cpu(\d+)/", p)
            mhz = int(Path(p).read_text().strip()) / 1000.0
            freqs_all.append(mhz)
            if m and int(m.group(1)) <= 11:
                freqs_pcore.append(mhz)
        except Exception:
            pass
    if freqs_all:
        tel["cpu_mhz_mean"] = round(sum(freqs_all) / len(freqs_all), 1)
        tel["cpu_mhz_max"] = round(max(freqs_all), 1)
    if freqs_pcore:
        tel["pcore_0_11_mhz_mean"] = round(sum(freqs_pcore) / len(freqs_pcore), 1)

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

    intel_gpu = {}
    for label, pattern in [
        ("gt_cur_mhz", "/sys/class/drm/card*/gt_cur_freq_mhz"),
        ("gt_act_mhz", "/sys/class/drm/card*/gt_act_freq_mhz"),
    ]:
        for gp in sorted(glob.glob(pattern)):
            try:
                intel_gpu[label] = int(Path(gp).read_text().strip())
                break
            except Exception:
                pass
    if intel_gpu:
        tel["intel_igpu"] = intel_gpu

    try:
        nv = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,clocks.current.graphics,clocks.current.memory,temperature.gpu,"
                "power.draw,power.limit,pstate,utilization.gpu,utilization.memory,"
                "memory.used,clocks_throttle_reasons.active",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        ).strip()
        if nv:
            parts = [x.strip() for x in nv.splitlines()[0].split(",")]
            if len(parts) >= 11:
                def _num(s: str) -> Any:
                    try:
                        return float(s)
                    except ValueError:
                        return s

                tel["nvidia"] = {
                    "name": parts[0],
                    "gfx_mhz": _num(parts[1]),
                    "mem_mhz": _num(parts[2]),
                    "temp_c": _num(parts[3]),
                    "power_w": _num(parts[4]),
                    "power_limit_w": _num(parts[5]),
                    "pstate": parts[6],
                    "util_gpu_pct": _num(parts[7]),
                    "util_mem_pct": _num(parts[8]),
                    "mem_used_mib": _num(parts[9]),
                    "throttle_mask": parts[10],
                }
    except Exception:
        pass

    return tel


def _find_verified_benchmark_pid(root_pid: int, expected_exe: Path) -> tuple[int | None, str | None]:
    """Walk descendant tree of root_pid and return ONLY a PID whose /proc/<pid>/exe
    resolves to expected_exe. Prevents sampling /usr/bin/time or taskset wrapper processes.
    """
    queue = [root_pid]
    seen = set()
    while queue:
        cur = queue.pop(0)
        if cur in seen:
            continue
        seen.add(cur)
        try:
            exe = Path(f"/proc/{cur}/exe").resolve()
            if exe == expected_exe:
                comm = Path(f"/proc/{cur}/comm").read_text().strip()
                return cur, comm
        except OSError:
            pass
        try:
            for task_dir in glob.glob(f"/proc/{cur}/task/[0-9]*"):
                children_txt = (Path(task_dir) / "children").read_text().split()
                for c in children_txt:
                    if c.isdigit():
                        queue.append(int(c))
        except OSError:
            pass
    return None, None


def parse_kb_map(text: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        k, rest = line.split(":", 1)
        toks = rest.strip().split()
        if toks and toks[0].isdigit():
            out[k.strip()] = int(toks[0])
    return out


def parse_process_time_file(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    txt = path.read_text(errors="replace")
    out: dict[str, Any] = {"raw_has_signal": "Command terminated by signal" in txt}
    patterns = {
        "terminated_signal": (r"Command terminated by signal (\d+)", int),
        "user_s": (r"User time \(seconds\):\s*([0-9.]+)", float),
        "sys_s": (r"System time \(seconds\):\s*([0-9.]+)", float),
        "cpu_pct": (r"Percent of CPU this job got:\s*(\d+)%", int),
        "max_rss_kib": (r"Maximum resident set size \(kbytes\):\s*(\d+)", int),
        "voluntary_cs": (r"Voluntary context switches:\s*(\d+)", int),
        "involuntary_cs": (r"Involuntary context switches:\s*(\d+)", int),
        "minor_faults": (r"Minor \(reclaiming a frame\) page faults:\s*(\d+)", int),
        "major_faults": (r"Major \(requiring I/O\) page faults:\s*(\d+)", int),
        "exit_status": (r"Exit status:\s*(\d+)", int),
    }
    for key, (pat, caster) in patterns.items():
        m = re.search(pat, txt)
        if m:
            out[key] = caster(m.group(1))
    m_el = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\):\s*([0-9:.]+)", txt)
    if m_el:
        parts = [float(p) for p in m_el.group(1).split(":")]
        if len(parts) == 2:
            out["elapsed_s"] = parts[0] * 60.0 + parts[1]
        elif len(parts) == 3:
            out["elapsed_s"] = parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]
    if "user_s" in out and "sys_s" in out:
        out["total_cpu_ms"] = (out["user_s"] + out["sys_s"]) * 1000.0
    return out


def compute_covered_workspace_bytes(
    cpu_ws_bytes: int | None,
    spk_ws_bytes: int | None,
    overlap_enabled: bool,
) -> tuple[int | None, str]:
    """Deduplicate CustomSgbm::workspace_bytes_ and SpeckleWorkspace::bytes():
    - When overlap_enabled is False (serial P0/P1), CustomSgbm::workspace_bytes_ ALREADY includes
      internal speckle_.bytes(); speckle_workspace_bytes is an included subset and MUST NOT be added again.
    - When overlap_enabled is True (overlap P2/P3), CustomSgbm::defer_speckle skips internal speckle_
      and StereoDepthAdapter uses external post_workspace; unique covered capacity is cpu_ws + spk_ws.
    """
    if cpu_ws_bytes is None:
        return None, "not_recorded_in_v23_csv"
    if cpu_ws_bytes == 0 and (spk_ws_bytes is None or spk_ws_bytes == 0):
        return 0, "not_applicable_opencv"
    if overlap_enabled:
        return cpu_ws_bytes + (spk_ws_bytes or 0), "external_addend"
    return cpu_ws_bytes, "included_subset"


def parse_smaps_breakdown(
    smaps_text: str,
    known_ledger_bytes: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Decompose /proc/<pid>/smaps into runtime/driver maps, OpenCV/system libs,
    thread stacks (including modern Linux guard+rw-p pthread stack pairs), and anonymous memory.
    Never sums host RSS with Device Buffer bytes.
    """
    hdr_re = re.compile(
        r"^([0-9a-f]+)-([0-9a-f]+)\s+(\S+)\s+([0-9a-f]+)\s+(\S+)\s+(\d+)\s*(.*)$"
    )
    vmas: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for line in smaps_text.splitlines():
        m = hdr_re.match(line)
        if m:
            if cur is not None:
                vmas.append(cur)
            cur = {
                "start": int(m.group(1), 16),
                "end": int(m.group(2), 16),
                "perms": m.group(3),
                "dev": m.group(5),
                "inode": int(m.group(6)),
                "name": m.group(7).strip(),
                "Size": 0,
                "Rss": 0,
                "Pss": 0,
                "Private_Dirty": 0,
                "Private_Clean": 0,
                "Shared_Dirty": 0,
                "Shared_Clean": 0,
                "Anonymous": 0,
            }
        elif cur is not None and ":" in line:
            k, rest = line.split(":", 1)
            toks = rest.strip().split()
            if toks and toks[0].isdigit() and k in cur:
                cur[k] = int(toks[0])
    if cur is not None:
        vmas.append(cur)

    # Identify pthread stacks: 4 kB '---p' anonymous guard immediately followed by 'rw-p' anonymous VMA
    pthread_stack_indices: set[int] = set()
    for i in range(len(vmas) - 1):
        g = vmas[i]
        s = vmas[i + 1]
        if (
            g["perms"] == "---p"
            and g["name"] == ""
            and g["Size"] in (4, 8)
            and s["perms"] == "rw-p"
            and s["name"] == ""
            and g["end"] == s["start"]
            and 128 <= s["Size"] <= 32768
        ):
            pthread_stack_indices.add(i)
            pthread_stack_indices.add(i + 1)

    buckets: dict[str, dict[str, int]] = {
        k: {"vma_count": 0, "virtual_kib": 0, "rss_kib": 0, "pss_kib": 0, "anon_kib": 0}
        for k in (
            "gpu_driver_and_device_maps",
            "opencv_and_math_libs",
            "benchmark_and_uav_libs",
            "system_libs_and_other_files",
            "thread_stacks",
            "anonymous_heap_and_arenas",
            "kernel_special_vmas",
        )
    }

    for idx, v in enumerate(vmas):
        nm = v["name"]
        low = nm.lower()
        if idx in pthread_stack_indices or nm.startswith("[stack"):
            b = "thread_stacks"
        elif nm.startswith(("[vdso]", "[vvar]", "[vsyscall]")):
            b = "kernel_special_vmas"
        elif any(
            tok in low
            for tok in (
                "/dev/nvidia",
                "/dev/dri/",
                "nvidia",
                "libcuda",
                "opencl",
                "igdrcl",
                "igdgmm",
                "intel-opencl",
                "igc",
                "nv-cache",
            )
        ):
            b = "gpu_driver_and_device_maps"
        elif any(tok in low for tok in ("libopencv", "libtbb", "openblas", "lapack", "blas")):
            b = "opencv_and_math_libs"
        elif any(
            tok in low
            for tok in (
                "custom_benchmark",
                "ai2_fixed_rate_benchmark",
                "uav_nav",
                "sgbm",
            )
        ):
            b = "benchmark_and_uav_libs"
        elif nm == "" or nm == "[heap]" or nm.startswith("[anon"):
            b = "anonymous_heap_and_arenas"
        else:
            b = "system_libs_and_other_files"

        rec = buckets[b]
        rec["vma_count"] += 1
        rec["virtual_kib"] += v["Size"]
        rec["rss_kib"] += v["Rss"]
        rec["pss_kib"] += v["Pss"]
        rec["anon_kib"] += v["Anonymous"]

    total_rss_kib = sum(x["rss_kib"] for x in buckets.values())
    total_pss_kib = sum(x["pss_kib"] for x in buckets.values())

    anon_accounting: dict[str, Any] = {}
    if known_ledger_bytes is not None:
        known_sum_kib = sum(known_ledger_bytes.values()) / 1024.0
        anon_rss_kib = buckets["anonymous_heap_and_arenas"]["rss_kib"]
        anon_pss_kib = buckets["anonymous_heap_and_arenas"]["pss_kib"]
        anon_accounting = {
            "known_in_process_capacity_kib": {
                k: round(val / 1024.0, 2) for k, val in known_ledger_bytes.items()
            },
            "known_in_process_capacity_sum_kib": round(known_sum_kib, 2),
            "sampled_anonymous_heap_rss_kib": anon_rss_kib,
            "sampled_anonymous_heap_pss_kib": anon_pss_kib,
            "anonymous_rss_minus_known_capacity_kib": round(anon_rss_kib - known_sum_kib, 2),
            "note": (
                "Known buffer figures are std::vector/cv::Mat allocated capacities (not guaranteed faulted/resident RSS) "
                "and exclude rectified Mats, Q4/LR/Depth outputs, temporary buffers, allocator metadata, and OpenCL host "
                "runtime arenas. Therefore anonymous_rss_minus_known_capacity_kib is a capacity-reference difference "
                "with estimation bounds, NOT an exact resident attribution."
            ),
        }

    return {
        "total_sampled_rss_kib": total_rss_kib,
        "total_sampled_pss_kib": total_pss_kib,
        "pthread_stack_guard_pairs_detected": len(pthread_stack_indices) // 2,
        "buckets": buckets,
        "anonymous_accounting": anon_accounting,
    }


def parse_active_configs_from_stderr(stderr_text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    m_sel = re.search(r"OpenCL SGM selected=(.+?)\s+OpenCL C1\.2", stderr_text)
    if m_sel:
        out["opencl_selected_device"] = m_sel.group(1).strip()
    m_dev = re.search(r"OpenCL device version=(.+?) driver=(.+?) C=(.+)", stderr_text)
    if m_dev:
        out["opencl_device_version"] = m_dev.group(1).strip()
        out["opencl_driver_version"] = m_dev.group(2).strip()
        out["opencl_c_version"] = m_dev.group(3).strip()
    m_lim = re.search(
        r"OpenCL limits compute_units=(\d+) max_wg=(\d+) global_mem=(\d+) max_alloc=(\d+) "
        r"local_mem=(\d+) local_type=(\d+) unified=(\S+)",
        stderr_text,
    )
    if m_lim:
        out["opencl_limits"] = {
            "compute_units": int(m_lim.group(1)),
            "max_wg": int(m_lim.group(2)),
            "global_mem": int(m_lim.group(3)),
            "max_alloc": int(m_lim.group(4)),
            "local_mem": int(m_lim.group(5)),
            "local_type": int(m_lim.group(6)),
            "unified": m_lim.group(7),
        }
    m_v24 = re.search(r"v24_active_config overlap=(\d+) speckle_opt=(\d+) shared=(\d+)", stderr_text)
    if m_v24:
        out["v24_active_config"] = {
            "overlap": int(m_v24.group(1)),
            "speckle_opt": int(m_v24.group(2)),
            "shared": int(m_v24.group(3)),
        }
    m_kern = re.search(r"actual_custom_kernel=(\d+) avx2_cpu=(\d+)", stderr_text)
    if m_kern:
        out["actual_custom_kernel"] = int(m_kern.group(1))
        out["avx2_cpu"] = int(m_kern.group(2))

    v23_traces = []
    for m in re.finditer(r"v23_active_config\s+(.+)", stderr_text):
        kv = {}
        for tok in m.group(1).split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                kv[k] = int(v) if v.lstrip("-").isdigit() else v
        v23_traces.append(kv)
    if v23_traces:
        out["v23_active_configs"] = v23_traces

    m_rss = re.search(
        r"peak_rss_kib=(\d+)\s+produced=(\d+)\s+rejected=(\d+)\s+processing_failures=(\d+)\s+output_failures=(\d+)",
        stderr_text,
    )
    if m_rss:
        out["adapter_exit_summary"] = {
            "peak_rss_kib": int(m_rss.group(1)),
            "produced": int(m_rss.group(2)),
            "rejected": int(m_rss.group(3)),
            "processing_failures": int(m_rss.group(4)),
            "output_failures": int(m_rss.group(5)),
        }
    return out


def _stop_process_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        proc.poll()
        try:
            os.killpg(proc.pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def execute_monitored(
    folder: Path,
    cmd: list[str],
    env: dict[str, str],
    affinity: str | None,
    timeout: int = 7200,
    allow_verify_resume: bool = False,
    sample_interval_s: float = 0.4,
) -> Path:
    """Execute a benchmark/test binary under GLOBAL_LOCK with verified-PID /proc sampling,
    stderr milestone timestamps (separating init/warmup/steady/teardown), contention snapshots,
    and strict refusal to overwrite existing runs (except matching completed verify runs when
    allow_verify_resume=True).
    """
    resolved_exe = Path(cmd[0]).resolve()
    if not resolved_exe.is_file() or not os.access(resolved_exe, os.X_OK):
        raise RuntimeError(f"Executable missing or not executable: {resolved_exe}")
    exe_sha = sha256_file(resolved_exe)
    run_cmd = [str(resolved_exe), *cmd[1:]]
    if affinity:
        run_cmd = ["taskset", "-c", affinity, *run_cmd]
    env_subset = {
        k: v for k, v in sorted(env.items()) if k.startswith(("SGBM_", "AI1_", "V24_", "OPENBLAS_"))
    }
    git_id = git_worktree_identity(ROOT)

    with GLOBAL_LOCK:
        contention_pre = check_competing_processes()
        if contention_pre["sgbm_collisions"]:
            raise RuntimeError(
                f"Competing SGBM/OpenCL benchmark processes detected: {contention_pre['sgbm_collisions']}"
            )

        if folder.exists():
            if not allow_verify_resume:
                raise RuntimeError(
                    f"Refusing to overwrite existing run directory: {folder}. Use a fresh campaign ID."
                )
            meta_file = folder / "metadata.json"
            can_skip = False
            skip_reason = "incomplete or changed"
            if meta_file.is_file():
                try:
                    prev = json.loads(meta_file.read_text())
                    ptime = parse_process_time_file(folder / "process.time")
                    if (
                        prev.get("status") == "passed"
                        and prev.get("exit_code") == 0
                        and not ptime.get("raw_has_signal", False)
                        and prev.get("resolved_executable_path") == str(resolved_exe)
                        and prev.get("executable_sha256") == exe_sha
                        and prev.get("command") == run_cmd
                        and prev.get("env") == env_subset
                        and prev.get("affinity") == affinity
                        and all((folder / fn).is_file() for fn in ("stdout.csv", "stderr.log", "process.time"))
                    ):
                        can_skip = True
                        skip_reason = "verified executable SHA256, command, env, and clean exit"
                except Exception as exc:
                    skip_reason = f"metadata error: {exc}"
            if can_skip:
                print(f"[SKIP PASS] {folder.name}: {skip_reason}", flush=True)
                return folder
            arch_root = folder.parent.parent / "runs-interrupted"
            arch_root.mkdir(parents=True, exist_ok=True)
            arch_dir = arch_root / f"{folder.name}-{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns()}"
            folder.rename(arch_dir)
            (arch_dir / "resume-archive.json").write_text(
                json.dumps(
                    {
                        "reason": skip_reason,
                        "original_path": str(folder),
                        "archived_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    },
                    indent=2,
                )
                + "\n"
            )
            print(f"[PRESERVED] {folder.name}: {skip_reason} -> {arch_dir}", flush=True)

        folder.mkdir(parents=True, exist_ok=False)
        (folder / "contention_pre.json").write_text(json.dumps(contention_pre, indent=2) + "\n")
        cpu_stat_pre = read_cpu_stat_totals()

        start_mono = time.monotonic()
        meta: dict[str, Any] = {
            "schema": "sgbm-v24-ai2-run-metadata-v1",
            "utc_start": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "worktree_root": git_id["worktree_root"],
            "git_head": git_id["git_head"],
            "git_branch": git_id["git_branch"],
            "production_clean": git_id["production_clean"],
            "resolved_executable_path": str(resolved_exe),
            "executable_sha256": exe_sha,
            "command": run_cmd,
            "env": env_subset,
            "affinity": affinity,
            "lock_wait_s": GLOBAL_LOCK.last_wait_s,
            "status": "running",
            "exit_code": None,
            "gpu_timing_note": (
                "host_overlap_ms intersects left CPU Speckle with right matcher host call interval; "
                "actual_gpu_overlap_ms remains null unless calibrated device-host clock correlation exists."
            ),
        }
        (folder / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"[START] {folder.name} exe={resolved_exe.name} ({exe_sha[:12]})", flush=True)

        milestones: list[dict[str, Any]] = []
        current_phase = ["init_preload"]
        samples: list[dict[str, Any]] = []
        stop_evt = threading.Event()
        stderr_lines: list[str] = []

        stdout_f = (folder / "stdout.csv").open("w")
        stderr_f = (folder / "stderr.log").open("w")
        error: BaseException | None = None
        rc: int | None = None

        try:
            proc = subprocess.Popen(
                ["/usr/bin/time", "-v", "-o", str(folder / "process.time"), *run_cmd],
                stdout=stdout_f,
                stderr=subprocess.PIPE,
                env=env,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            meta["wrapper_pid"] = proc.pid
            (folder / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")

            def _stderr_reader() -> None:
                assert proc.stderr is not None
                for line in proc.stderr:
                    t_rel = time.monotonic() - start_mono
                    stderr_f.write(line)
                    stderr_f.flush()
                    stderr_lines.append(line)
                    s = line.strip()
                    if s.startswith("unique_pairs=") or s.startswith("ai2_fixed_rate_benchmark started"):
                        current_phase[0] = "init_configure"
                        milestones.append({"t_s": round(t_rel, 6), "event": "preload_done", "line": s[:160]})
                    if s.startswith("opencv=") or s.startswith("ai2_fixed_rate_benchmark started"):
                        current_phase[0] = "warmup_and_steady"
                        milestones.append({"t_s": round(t_rel, 6), "event": "configure_done", "line": s[:160]})
                    elif s.startswith("v23_active_config "):
                        milestones.append({"t_s": round(t_rel, 6), "event": "first_gpu_dispatch", "line": s[:160]})
                    elif s.startswith("peak_rss_kib="):
                        current_phase[0] = "teardown"
                        milestones.append({"t_s": round(t_rel, 6), "event": "run_loop_done", "line": s[:160]})

            def _sampler() -> None:
                captured_steady_smaps = False
                while not stop_evt.is_set():
                    t_rel = time.monotonic() - start_mono
                    rec: dict[str, Any] = {
                        "t_s": round(t_rel, 4),
                        "phase": current_phase[0],
                        "host": sample_host_telemetry(),
                    }
                    b_pid, b_comm = _find_verified_benchmark_pid(proc.pid, resolved_exe)
                    if b_pid is not None:
                        rec["benchmark_pid"] = b_pid
                        rec["benchmark_comm"] = b_comm
                        rec["pid_verified_against_exe"] = True
                        try:
                            rollup_txt = Path(f"/proc/{b_pid}/smaps_rollup").read_text()
                            status_txt = Path(f"/proc/{b_pid}/status").read_text()
                            rl = parse_kb_map(rollup_txt)
                            st = parse_kb_map(status_txt)
                            rec["proc_mem_kib"] = {
                                "vm_rss_kib": st.get("VmRSS", rl.get("Rss", 0)),
                                "vm_hwm_kib": st.get("VmHWM", 0),
                                "rss_anon_kib": st.get("RssAnon", 0),
                                "rss_file_kib": st.get("RssFile", 0),
                                "rss_shmem_kib": st.get("RssShmem", 0),
                                "pss_kib": rl.get("Pss", 0),
                                "pss_anon_kib": rl.get("Pss_Anon", 0),
                                "pss_file_kib": rl.get("Pss_File", 0),
                                "pss_shmem_kib": rl.get("Pss_Shmem", 0),
                                "threads": st.get("Threads", 0),
                                "voluntary_cs": st.get("voluntary_ctxt_switches", 0),
                                "involuntary_cs": st.get("nonvoluntary_ctxt_switches", 0),
                            }
                            if (
                                not captured_steady_smaps
                                and current_phase[0] == "warmup_and_steady"
                                and t_rel >= 0.8
                            ):
                                smaps_raw = Path(f"/proc/{b_pid}/smaps").read_text()
                                (folder / "sample.smaps").write_text(smaps_raw)
                                captured_steady_smaps = True
                                rec["captured_sample_smaps"] = True
                        except OSError as exc:
                            rec["proc_sample_error"] = str(exc)
                    else:
                        rec["pid_verified_against_exe"] = False
                    samples.append(rec)
                    stop_evt.wait(sample_interval_s)

            t_err = threading.Thread(target=_stderr_reader, daemon=True)
            t_smp = threading.Thread(target=_sampler, daemon=True)
            t_err.start()
            t_smp.start()

            try:
                deadline = start_mono + timeout
                heartbeat = start_mono + 10.0
                while proc.poll() is None:
                    now = time.monotonic()
                    if now >= deadline:
                        raise subprocess.TimeoutExpired(run_cmd, timeout)
                    try:
                        proc.wait(timeout=min(1.0, max(0.02, deadline - now)))
                    except subprocess.TimeoutExpired:
                        pass
                    if proc.poll() is None and time.monotonic() >= heartbeat:
                        last_line = stderr_lines[-1].strip()[-120:] if stderr_lines else current_phase[0]
                        print(
                            f"[RUNNING {time.monotonic() - start_mono:.0f}s] {folder.name}: {last_line}",
                            flush=True,
                        )
                        heartbeat = time.monotonic() + 10.0
                rc = proc.returncode
            except BaseException as exc:
                error = exc
                _stop_process_group(proc)
                rc = proc.returncode
            finally:
                stop_evt.set()
                t_smp.join(timeout=5.0)
                t_err.join(timeout=5.0)
        finally:
            stdout_f.close()
            stderr_f.close()

        wall_s = time.monotonic() - start_mono
        cpu_stat_post = read_cpu_stat_totals()
        contention_post = check_competing_processes()
        (folder / "contention_post.json").write_text(json.dumps(contention_post, indent=2) + "\n")

        host_cpu_busy_pct = None
        if cpu_stat_pre and cpu_stat_post:
            dtot = cpu_stat_post[0] - cpu_stat_pre[0]
            didle = cpu_stat_post[1] - cpu_stat_pre[1]
            if dtot > 0:
                host_cpu_busy_pct = round(100.0 * (dtot - didle) / dtot, 2)

        ptime = parse_process_time_file(folder / "process.time")
        stderr_full = "".join(stderr_lines)
        active_cfg = parse_active_configs_from_stderr(stderr_full)

        verified_samples = [s for s in samples if s.get("pid_verified_against_exe")]
        sampled_max_pss_kib = (
            max(s["proc_mem_kib"]["pss_kib"] for s in verified_samples if "proc_mem_kib" in s)
            if any("proc_mem_kib" in s for s in verified_samples)
            else None
        )
        sampled_max_rss_kib = (
            max(s["proc_mem_kib"]["vm_rss_kib"] for s in verified_samples if "proc_mem_kib" in s)
            if any("proc_mem_kib" in s for s in verified_samples)
            else None
        )

        # Fallback: if run was shorter than 0.8s and sample.smaps wasn't written yet, that's explicit
        smaps_breakdown = None
        if (folder / "sample.smaps").is_file():
            smaps_breakdown = parse_smaps_breakdown((folder / "sample.smaps").read_text(errors="replace"))
            (folder / "smaps_breakdown.json").write_text(json.dumps(smaps_breakdown, indent=2) + "\n")

        (folder / "telemetry.json").write_text(
            json.dumps(
                {
                    "host_cpu_busy_pct_over_run": host_cpu_busy_pct,
                    "milestones": milestones,
                    "verified_pid_sample_count": len(verified_samples),
                    "total_sample_count": len(samples),
                    "sampled_max_pss_kib_not_exact_peak": sampled_max_pss_kib,
                    "sampled_max_rss_kib": sampled_max_rss_kib,
                    "samples": samples,
                },
                indent=2,
            )
            + "\n"
        )

        terminated_by_sig = ptime.get("raw_has_signal", False) or (rc is not None and rc < 0)
        if isinstance(error, KeyboardInterrupt):
            status = "interrupted"
        elif isinstance(error, subprocess.TimeoutExpired):
            status = "timeout"
        elif error is not None or rc != 0 or terminated_by_sig:
            status = "failed"
        else:
            status = "passed"

        meta.update(
            utc_end=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            exit_code=rc,
            status=status,
            wall_s=wall_s,
            host_cpu_busy_pct=host_cpu_busy_pct,
            process_time=ptime,
            sampled_max_pss_kib_not_exact_peak=sampled_max_pss_kib,
            verified_pid_samples=len(verified_samples),
            milestones=milestones,
            active_config_observed=active_cfg,
        )
        if error is not None:
            meta["error_type"] = type(error).__name__
        (folder / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"[{status.upper()} {wall_s:.2f}s] {folder.name} rc={rc}", flush=True)

        if error is not None:
            raise error
        if status != "passed":
            tail = "\n".join(stderr_lines[-25:])
            raise RuntimeError(f"Run {folder.name} failed (rc={rc}, signal={terminated_by_sig}):\n{tail}")

    return folder


def parse_benchmark_csv(folder: Path) -> list[dict[str, str]]:
    lines = (folder / "stdout.csv").read_text(errors="replace").splitlines()
    hdr_idx = next(
        (i for i, l in enumerate(lines) if l.startswith("frame,processing_ms,")),
        None,
    )
    if hdr_idx is None:
        raise RuntimeError(f"Missing CSV header in {folder / 'stdout.csv'}")
    ncols = len(lines[hdr_idx].split(","))
    data_lines = [
        l for l in lines[hdr_idx + 1 :] if l.split(",")[0].isdigit() and len(l.split(",")) == ncols
    ]
    return list(csv.DictReader([lines[hdr_idx], *data_lines]))


def summarize_benchmark_run(folder: Path, expected_frames: int | None = None) -> dict[str, Any]:
    rows = parse_benchmark_csv(folder)
    if expected_frames is not None and len(rows) != expected_frames:
        raise RuntimeError(f"{folder.name}: expected {expected_frames} frames, got {len(rows)}")
    if not rows:
        raise RuntimeError(f"{folder.name}: zero frame rows in stdout.csv")

    meta = json.loads((folder / "metadata.json").read_text())
    ptime = meta.get("process_time", {})
    tel = json.loads((folder / "telemetry.json").read_text())

    col = lambda k: [float(r[k]) for r in rows]
    events_profiled = int(float(rows[0]["left_events_profiled"])) == 1

    stats_by_col = {k: stat_dict(col(k)) for k in rows[0]}
    if not events_profiled:
        gpu_event_fields = [
            "h2d",
            "feature_gpu",
            "bt_gpu",
            "block_gpu",
            "bt_block_fused",
            "d2h",
            "device_copy_ms",
            "path0",
            "path1",
            "path2",
            "wta_gpu",
            "box_h",
            "box_v",
        ]
        for side in ("left", "right"):
            for f in gpu_event_fields:
                stats_by_col[f"{side}_{f}"] = None

    has_col = lambda k: k in rows[0]
    dev_bytes = int(max(max(col("left_device_bytes")), max(col("right_device_bytes"))))
    cpu_ws_bytes = int(max(col("cpu_workspace_bytes"))) if has_col("cpu_workspace_bytes") else None
    spk_ws_bytes = (
        int(max(col("speckle_workspace_bytes"))) if has_col("speckle_workspace_bytes") else None
    )
    steady_wall_ms = sum(col("submit_wait_ms"))
    steady_cpu_ms = sum(col("cpu_ms"))
    steady_vcsw = int(sum(col("voluntary_cs")))
    steady_ivcsw = int(sum(col("involuntary_cs")))

    # Separate init, warmup, steady-state, and teardown from stderr milestones + steady CSV sum
    ms_map = {m["event"]: m["t_s"] * 1000.0 for m in meta.get("milestones", [])}
    total_wall_ms = meta.get("wall_s", 0.0) * 1000.0
    t_preload = ms_map.get("preload_done")
    t_cfg = ms_map.get("configure_done")
    t_loop_done = ms_map.get("run_loop_done")

    phase_wall_ms = {
        "init_preload_ms": round(t_preload, 3) if t_preload is not None else None,
        "init_configure_ms": (
            round(t_cfg - t_preload, 3) if (t_cfg is not None and t_preload is not None) else None
        ),
        "warmup_est_ms": (
            round(max(0.0, (t_loop_done - t_cfg) - steady_wall_ms), 3)
            if (t_loop_done is not None and t_cfg is not None)
            else None
        ),
        "steady_measured_ms": round(steady_wall_ms, 3),
        "teardown_ms": (
            round(max(0.0, total_wall_ms - t_loop_done), 3) if t_loop_done is not None else None
        ),
        "total_process_wall_ms": round(total_wall_ms, 3),
    }

    # Re-run smaps accounting with deduplicated known in-process buffer capacities if sample.smaps exists
    v24_obs = meta.get("active_config_observed", {}).get("v24_active_config") or {}
    overlap_enabled = bool(v24_obs.get("overlap", 0) == 1)
    covered_ws_bytes, spk_rel = compute_covered_workspace_bytes(
        cpu_ws_bytes, spk_ws_bytes, overlap_enabled
    )
    smaps_summary = None
    if (folder / "sample.smaps").is_file():
        known_ledger: dict[str, int] = {
            "replay_preload_35pairs_raw_pixels": 35 * 2 * 816 * 608,
            "rectify_remap_luts_4x_float32": 4 * 816 * 608 * 4,
        }
        if covered_ws_bytes is not None:
            known_ledger["covered_unique_sgbm_and_speckle_workspace_capacity"] = covered_ws_bytes
        smaps_summary = parse_smaps_breakdown(
            (folder / "sample.smaps").read_text(errors="replace"), known_ledger
        )
        (folder / "smaps_breakdown.json").write_text(json.dumps(smaps_summary, indent=2) + "\n")

    summary = {
        "run_name": folder.name,
        "resolved_executable_path": meta["resolved_executable_path"],
        "executable_sha256": meta["executable_sha256"],
        "git_head": meta["git_head"],
        "frames": len(rows),
        "events_profiled": events_profiled,
        "active_config_observed": meta.get("active_config_observed", {}),
        "processing_ms": stats_by_col["processing_ms"],
        "submit_wait_ms": stats_by_col["submit_wait_ms"],
        "cpu_ms": stats_by_col["cpu_ms"],
        "remap_ms": stats_by_col["remap_ms"],
        "pair_ms": stats_by_col["pair_ms"],
        "post_ms": stats_by_col["post_ms"],
        "lr_ms": stats_by_col["lr_ms"],
        "depth_ms": stats_by_col["depth_ms"],
        "speckle_pair_ms": stat_dict(
            [float(r["left_speckle_ms"]) + float(r["right_speckle_ms"]) for r in rows]
        ),
        "left_speckle_ms": stats_by_col["left_speckle_ms"],
        "right_speckle_ms": stats_by_col["right_speckle_ms"],
        "worker_wait_ms": stats_by_col.get("worker_wait_ms"),
        "host_overlap_ms": stats_by_col.get("host_overlap_ms"),
        "actual_gpu_overlap_ms": None,
        "enqueue_pair_ms": stat_dict(
            [float(r["left_enqueue"]) + float(r["right_enqueue"]) for r in rows]
        ),
        "wait_pair_ms": stat_dict(
            [float(r["left_wait"]) + float(r["right_wait"]) for r in rows]
        ),
        "launches_per_frame": float(rows[0]["left_launches"]) + float(rows[0]["right_launches"]),
        "device_bytes": dev_bytes,
        "device_mib": round(dev_bytes / (1024.0 ** 2), 4),
        "cpu_workspace_bytes": cpu_ws_bytes,
        "speckle_workspace_bytes": spk_ws_bytes,
        "speckle_workspace_relation": spk_rel,
        "covered_unique_workspace_bytes": covered_ws_bytes,
        "peak_rss_kib": ptime.get("max_rss_kib"),
        "peak_rss_mib": (
            round(ptime["max_rss_kib"] / 1024.0, 3) if "max_rss_kib" in ptime else None
        ),
        "sampled_max_pss_kib_not_exact_peak": tel.get("sampled_max_pss_kib_not_exact_peak"),
        "sampled_max_pss_mib_not_exact_peak": (
            round(tel["sampled_max_pss_kib_not_exact_peak"] / 1024.0, 3)
            if tel.get("sampled_max_pss_kib_not_exact_peak") is not None
            else None
        ),
        "process_user_s": ptime.get("user_s"),
        "process_sys_s": ptime.get("sys_s"),
        "steady_state_totals": {
            "wall_ms": round(steady_wall_ms, 3),
            "cpu_core_ms": round(steady_cpu_ms, 3),
            "voluntary_cs": steady_vcsw,
            "involuntary_cs": steady_ivcsw,
        },
        "phase_wall_ms": phase_wall_ms,
        "quality_counts": {
            "sampled": int(float(rows[0]["sampled"])),
            "matched_mean": sum(col("matched")) / len(rows),
            "valid_mean": sum(col("valid")) / len(rows),
        },
        "host_cpu_busy_pct": meta.get("host_cpu_busy_pct"),
        "statistics": stats_by_col,
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
