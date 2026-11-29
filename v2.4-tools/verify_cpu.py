#!/usr/bin/env python3
"""CPU-only equivalence check against canonical 140-file independent scalar golden.
Verifies exact expected filenames and SHA256s before and after; never creates missing golden files
and never issues GPU acceptance stamps.
"""
from __future__ import annotations

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "v2.4-ai2-tools"))
import ai2_common as cm


def main() -> None:
    out_dir = ROOT / "experiment-build/v2.4-ai2-results/correctness"
    out_dir.mkdir(parents=True, exist_ok=True)
    gold_dir = out_dir / "depth-golden-readonly"

    cm.verify_dataset_integrity(cm.DEFAULT_DATA_DIR)
    before = cm.prepare_readonly_golden_copy(gold_dir, cm.DEFAULT_GOLDEN_SRC)

    exe = (cm.BUILD_V24 / "custom_benchmark").resolve()
    if not exe.is_file():
        raise RuntimeError(f"Missing binary: {exe}")

    records = []
    with cm.GLOBAL_LOCK:
        for opt in (0, 1):
            env = {
                **cm.clean_env(),
                "V24_SPECKLE_OPT": str(opt),
                "V24_CPU_GPU_OVERLAP": "0",
                "SGBM_Q4_DIR": str(gold_dir),
                "SGBM_PROFILE": "0",
                "OPENBLAS_NUM_THREADS": "1",
            }
            cmd = [
                str(exe),
                str(cm.DEFAULT_DATA_DIR.resolve()),
                "4",
                "1",
                "0",
                "35",
                "128",
                "avx2",
                "3",
                "0",
            ]
            folder = cm.execute_monitored(
                out_dir / f"cpu-golden-opt{opt}",
                cmd,
                env,
                affinity="0-11",
                allow_verify_resume=True,
            )
            records.append(
                {
                    "opt": opt,
                    "folder": str(folder),
                    "resolved_executable_path": str(exe),
                    "executable_sha256": cm.sha256_file(exe),
                }
            )

    after = cm.assert_golden_unchanged(gold_dir, before)
    (out_dir / "golden-integrity.json").write_text(
        json.dumps(
            {
                "golden_dir": str(gold_dir),
                "file_count": len(after),
                "unchanged": True,
                "runs": records,
                "files": after,
            },
            indent=2,
        )
        + "\n"
    )
    print(
        f"PASS CPU AVX2 opt0/opt1 hover35: all 140 expected golden files verified & unchanged ({exe}). GPU not tested."
    )


if __name__ == "__main__":
    main()
