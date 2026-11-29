#!/usr/bin/env python3
"""Pre-F self-test for AI2 harness scheduling, lock re-entrancy/self-deadlock guard,
verified-PID /proc sampling, smaps parser, golden identity guard, and GPU acceptance gates.

Uses an isolated temp lock file so it never contends with /tmp/sgbm-local-benchmark.lock
or launches any GPU workload.
"""
from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))
import ai2_common as cm
import ai2_campaign as camp


def assert_raises(exc_type, fn, substr: str = "") -> None:
    try:
        fn()
    except exc_type as exc:
        if substr and substr not in str(exc):
            raise AssertionError(f"Expected '{substr}' in '{exc}'")
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")


def test_lock_reentrancy_and_self_deadlock(tmp_dir: Path) -> None:
    lock_file = tmp_dir / "test-bench.lock"
    lk = cm.BenchmarkLock(lock_file)
    # 1. Re-entrant inside same Python process (simulating ABBA block -> 4 inner execute() calls)
    with lk:
        assert lk._depth == 1
        with lk:
            assert lk._depth == 2
        assert lk._depth == 1
    assert lk._depth == 0

    # 2. Subprocess ancestor self-deadlock detection when parent holds lock
    with lk:
        code = (
            f"import sys; sys.path.insert(0, {str(TOOLS_DIR)!r}); "
            f"import ai2_common as cm; from pathlib import Path; "
            f"lk2 = cm.BenchmarkLock(Path({str(lock_file)!r})); "
            f"lk2.__enter__()"
        )
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=5)
        assert p.returncode != 0 and "Self-deadlock prevented" in p.stderr, p.stderr
    print("PASS lock re-entrancy & ancestor self-deadlock guard")


def test_golden_guard(tmp_dir: Path) -> None:
    gold_copy = tmp_dir / "gold-ro"
    snap = cm.prepare_readonly_golden_copy(gold_copy)
    assert len(snap) == 140
    cm.assert_golden_unchanged(gold_copy, snap)

    # Corrupt copy in another writable dir -> must fail filename/hash checks
    bad_dir = tmp_dir / "gold-bad"
    shutil.copytree(cm.DEFAULT_GOLDEN_SRC, bad_dir)
    extra = bad_dir / "extra.txt"
    extra.write_text("x")
    assert_raises(RuntimeError, lambda: cm.verify_golden_directory(bad_dir), "filename set mismatch")
    extra.unlink()

    one_file = bad_dir / "frame0-depth.bin"
    orig = one_file.read_bytes()
    one_file.write_bytes(bytes([orig[0] ^ 0xFF]) + orig[1:])
    assert_raises(RuntimeError, lambda: cm.verify_golden_directory(bad_dir), "content mismatch")

    one_file.unlink()
    assert_raises(RuntimeError, lambda: cm.verify_golden_directory(bad_dir), "filename set mismatch")
    print("PASS 140-file golden filename + SHA256 + read-only guard")


def test_verified_pid_and_smaps_sampling(tmp_dir: Path, test_exe: Path) -> None:
    # Point cm.GLOBAL_LOCK temporarily to an isolated test lock
    orig_lock = cm.GLOBAL_LOCK
    cm.GLOBAL_LOCK = cm.BenchmarkLock(tmp_dir / "exec-test.lock")
    try:
        run_dir = tmp_dir / "runs/pid-check"
        cm.execute_monitored(
            run_dir,
            [str(test_exe)],
            cm.clean_env(),
            affinity="0-3",
            sample_interval_s=0.05,
        )
        meta = json.loads((run_dir / "metadata.json").read_text())
        tel = json.loads((run_dir / "telemetry.json").read_text())
        assert meta["status"] == "passed"
        assert meta["resolved_executable_path"] == str(test_exe.resolve())
        assert tel["verified_pid_sample_count"] >= 1, "Must capture >=1 verified benchmark PID sample"
        for s in tel["samples"]:
            if s.get("pid_verified_against_exe"):
                assert s["benchmark_comm"] == test_exe.name[:15], s["benchmark_comm"]

        # Refuses overwrite without allow_verify_resume
        assert_raises(
            RuntimeError,
            lambda: cm.execute_monitored(run_dir, [str(test_exe)], cm.clean_env(), affinity="0-3"),
            "Refusing to overwrite",
        )
    finally:
        cm.GLOBAL_LOCK = orig_lock
    print("PASS verified-PID /proc/<pid>/exe sampling & overwrite refusal")


def test_acceptance_gate_rules(tmp_dir: Path, dummy_bench: Path) -> None:
    # Temporarily point BUILD_V24 to a dummy dir with custom_benchmark symlink for gate testing
    fake_build = tmp_dir / "fake-build"
    fake_build.mkdir()
    (fake_build / "custom_benchmark").symlink_to(dummy_bench)
    orig_b24 = cm.BUILD_V24
    cm.BUILD_V24 = fake_build
    try:
        out_root = tmp_dir / "results"
        out_root.mkdir()
        # 1. Missing GPU_ACCEPTANCE.json (even if GPU_VERIFY_MATRIX.json exists!)
        (out_root / "GPU_VERIFY_MATRIX.json").write_text(json.dumps({"full_acceptance": False}))
        assert_raises(
            RuntimeError,
            lambda: camp.require_acceptance_gate(out_root, "RTX", "RTX|preset=J8|T=32|R=1|WG=16|P0"),
            "missing",
        )

        git_id = cm.git_worktree_identity(cm.ROOT)
        bench_sha = cm.sha256_file(fake_build / "custom_benchmark")
        (fake_build / "CMakeCache.txt").write_text("CMAKE_BUILD_TYPE:STRING=Release\n")
        identity_fields = {
            "git_identity": git_id,
            "v24_cmake_cache": cm.parse_cmake_cache(fake_build),
            "v24_targets": cm.collect_target_hashes(fake_build),
        }

        # 2. Incomplete coverage -> blocked
        bad_stamp = {
            **identity_fields,
            "binary_sha256": bench_sha,
            "full_acceptance": True,
            "device_acceptance": {
                "RTX": {
                    "accepted": True,
                    "coverage": {
                        k: (k != "gpu_fault_injection_and_transfer_drain")
                        for k in cm.REQUIRED_ACCEPTANCE_COVERAGE
                    },
                }
            },
            "accepted_config_tuples": ["RTX|preset=J8|T=32|R=1|WG=16|P0"],
        }
        (out_root / "GPU_ACCEPTANCE.json").write_text(json.dumps(bad_stamp))
        assert_raises(
            RuntimeError,
            lambda: camp.require_acceptance_gate(out_root, "RTX", "RTX|preset=J8|T=32|R=1|WG=16|P0"),
            "has not passed full GPU acceptance",
        )

        # 3. Valid RTX stamp, Intel failed -> RTX allowed for T32, Intel blocked, RTX T64 blocked until verified!
        good_rtx_only = {
            **identity_fields,
            "binary_sha256": bench_sha,
            "full_acceptance": True,
            "device_acceptance": {
                "RTX": {
                    "accepted": True,
                    "coverage": {k: True for k in cm.REQUIRED_ACCEPTANCE_COVERAGE},
                },
                "Intel": {
                    "accepted": False,
                    "coverage": {k: False for k in cm.REQUIRED_ACCEPTANCE_COVERAGE},
                },
            },
            "accepted_config_tuples": ["RTX|preset=J8|T=32|R=1|WG=16|P0"],
        }
        (out_root / "GPU_ACCEPTANCE.json").write_text(json.dumps(good_rtx_only))
        camp.require_acceptance_gate(out_root, "RTX", "RTX|preset=J8|T=32|R=1|WG=16|P0")
        assert_raises(
            RuntimeError,
            lambda: camp.require_acceptance_gate(out_root, "Intel", "Intel|preset=J8|T=32|R=1|WG=16|P0"),
            "Intel has not passed",
        )
        assert_raises(
            RuntimeError,
            lambda: camp.require_acceptance_gate(out_root, "RTX", "RTX|preset=J8|T=64|R=1|WG=16|P0"),
            "outside verified acceptance scope",
        )

        # 4. Tool/doc commit change vs production freeze G:
        # Must REJECT if full production/target hashes are missing, or if any source/target hash differs;
        # Must PASS only when ALL production sources, kernels, CMake cache, and target hashes match!
        (fake_build / "CMakeCache.txt").write_text("CMAKE_BUILD_TYPE:STRING=Release\n")
        fake_cache = cm.parse_cmake_cache(fake_build)
        fake_targets = cm.collect_target_hashes(fake_build)
        stamp_different_head_missing_hashes = {
            **good_rtx_only,
            "git_identity": {"git_head": "0000000000000000000000000000000000000000"},
        }
        (out_root / "GPU_ACCEPTANCE.json").write_text(json.dumps(stamp_different_head_missing_hashes))
        assert_raises(
            RuntimeError,
            lambda: camp.require_acceptance_gate(out_root, "RTX", "RTX|preset=J8|T=32|R=1|WG=16|P0"),
            "lacks full production/target hashes",
        )

        stamp_different_head_full_match = {
            **good_rtx_only,
            "git_identity": {
                **git_id,
                "git_head": "1111111111111111111111111111111111111111",
            },
            "v24_cmake_cache": fake_cache,
            "v24_targets": fake_targets,
        }
        (out_root / "GPU_ACCEPTANCE.json").write_text(json.dumps(stamp_different_head_full_match))
        camp.require_acceptance_gate(out_root, "RTX", "RTX|preset=J8|T=32|R=1|WG=16|P0")

        # Tamper a single source hash -> must REJECT!
        tampered_srcs = dict(git_id["production_sources_sha256"])
        first_src = sorted(tampered_srcs)[0]
        tampered_srcs[first_src] = "f" * 64
        stamp_tampered_src = {
            **stamp_different_head_full_match,
            "git_identity": {
                **stamp_different_head_full_match["git_identity"],
                "production_sources_sha256": tampered_srcs,
            },
        }
        (out_root / "GPU_ACCEPTANCE.json").write_text(json.dumps(stamp_tampered_src))
        assert_raises(
            RuntimeError,
            lambda: camp.require_acceptance_gate(out_root, "RTX", "RTX|preset=J8|T=32|R=1|WG=16|P0"),
            "production_sources_sha256 changed",
        )
        # Unchanged HEAD must not bypass identity verification either.
        stamp_tampered_src["git_identity"]["git_head"] = git_id["git_head"]
        (out_root / "GPU_ACCEPTANCE.json").write_text(json.dumps(stamp_tampered_src))
        assert_raises(RuntimeError,
                      lambda: camp.require_acceptance_gate(out_root, "RTX"),
                      "production_sources_sha256 changed")
        (out_root / "GPU_ACCEPTANCE.json").write_text(json.dumps(stamp_different_head_full_match))
        (fake_build / "CMakeCache.txt").write_text("CMAKE_BUILD_TYPE:STRING=Debug\n")
        assert_raises(RuntimeError,
                      lambda: camp.require_acceptance_gate(out_root, "RTX"),
                      "CMake cache configuration changed")
        (fake_build / "CMakeCache.txt").write_text("CMAKE_BUILD_TYPE:STRING=Release\n")
        changed_target = json.loads(json.dumps(stamp_different_head_full_match))
        changed_target["v24_targets"]["custom_benchmark"]["sha256"] = "0" * 64
        (out_root / "GPU_ACCEPTANCE.json").write_text(json.dumps(changed_target))
        assert_raises(RuntimeError,
                      lambda: camp.require_acceptance_gate(out_root, "RTX"),
                      "target custom_benchmark SHA256 changed")
    finally:
        cm.BUILD_V24 = orig_b24

    # 5. Memory deduplication rules (P0/P1 included subset vs P3 external addend)
    assert cm.compute_covered_workspace_bytes(7210496, 3969024, False) == (7210496, "included_subset")
    assert cm.compute_covered_workspace_bytes(5722112, 2480640, False) == (5722112, "included_subset")
    assert cm.compute_covered_workspace_bytes(3241472, 2480640, True) == (5722112, "external_addend")
    print("PASS GPU_ACCEPTANCE gate rules (matrix-only, partial device, out-of-scope, H-vs-G provenance, and workspace deduplication)")


def main() -> None:
    test_exe = cm.BUILD_AI2 / "ai2_producer_contract_test"
    if not test_exe.is_file():
        raise SystemExit(f"Build {test_exe} first before running test_harness_logic.py")

    host_sh = (cm.ROOT / "v2.4-tools/host_gpu_check.sh").read_text()
    assert "sgbm-benchmark-v2.4-pipeline" not in host_sh, "host_gpu_check.sh still has hardcoded path!"
    subprocess.run(["bash", "-n", str(cm.ROOT / "v2.4-tools/host_gpu_check.sh")], check=True)

    with tempfile.TemporaryDirectory(prefix="ai2-harness-selftest-") as td:
        tmp = Path(td)
        test_lock_reentrancy_and_self_deadlock(tmp)
        test_golden_guard(tmp)
        test_verified_pid_and_smaps_sampling(tmp, test_exe)
        test_acceptance_gate_rules(tmp, test_exe)

    print("ALL PASS test_harness_logic.py")


if __name__ == "__main__":
    main()
