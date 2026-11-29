#!/usr/bin/env python3
"""Async producer golden-correctness campaign (NOT a performance run).

Runs ai2_fixed_rate_benchmark with --verify-golden-dir for RTX/Intel x P0/P3 in a
no-overwrite scenario and a scenario that must overwrite pending frames. Only
actually produced frames are compared; overwritten inputs have no output.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ai2_common as cm
import ai2_campaign as camp

CAMPAIGN = "c10-async-golden-correctness"
# (device, spec, scenario, fps, warmup, measured, must_overwrite)
SCEN = []
for dev, nod_fps, ov_fps in (("RTX", 5.0, 60.0), ("Intel", 1.0, 20.0)):
    for spec in ("P0", "P3"):
        SCEN.append((dev, spec, "no_overwrite", nod_fps, 5, 35, False))
        SCEN.append((dev, spec, "forced_overwrite", ov_fps, 10, 70, True))


def main():
    out_root = cm.OUT_DEFAULT
    camp_dir = out_root / "campaigns" / CAMPAIGN
    if camp_dir.exists():
        raise SystemExit(f"refusing to overwrite {camp_dir}")
    gold_dir = out_root / "correctness/depth-golden-readonly"
    before = cm.verify_golden_directory(gold_dir)  # must exist, full 140 identity
    assert len(before) == 140
    git_id = cm.git_worktree_identity(cm.ROOT)
    camp_dir.mkdir(parents=True)
    records = []
    with cm.GLOBAL_LOCK:
        for dev, spec, scen, fps, wu, meas, must_ow in SCEN:
            cand = camp.parse_candidate_spec(spec, dev)
            camp.require_acceptance_gate(out_root, dev, cand["tuple_key"])
            name = f"{dev}-{spec}-{scen}-fps{fps:g}"
            rec = {"name": name, "device": dev, "variant": spec, "scenario": scen,
                   "fps": fps, "warmup_inputs": wu, "measured_inputs": meas,
                   "expected_overwrite": must_ow}
            try:
                s = camp._run_one_fixed_rate(camp_dir / "runs" / name, cand, fps, wu, meas,
                                             "0-11", verify_golden_dir=gold_dir)
                gv = s["golden_verification_summary"]
                ow = s["adapter_stats"]["overwritten_pairs"]
                rec.update({
                    "golden_check_status": s["golden_check_status"],
                    "golden_check_rc": s["golden_check_rc"],
                    "verified_outputs_total": gv["verified_outputs_total"],
                    "verified_unique_pair_indices_all": gv["verified_unique_pair_indices_all"],
                    "overwritten_inputs": ow,
                    "produced": s["adapter_stats"]["produced_frames"],
                    "submitted": s["adapter_stats"]["submitted_pairs"],
                    "conservation_ok": s["total_conservation_ok"] and s["measured_conservation_ok"],
                    "overwrite_expectation_met": (ow > 0) if must_ow else (ow == 0),
                    "run_exit": "ok",
                    "run_dir": str(camp_dir / "runs" / name),
                    "unverified_note": "overwritten inputs produced no output and are NOT verified"
                                       if ow else "no inputs overwritten",
                })
            except Exception as exc:  # record, never mask
                rec.update({"run_exit": "failed", "error": str(exc)[:2000],
                            "golden_check_status": "fail_or_unknown"})
            records.append(rec)
            print("[ASYNC-GOLDEN]", json.dumps({k: rec.get(k) for k in
                  ("name", "golden_check_status", "verified_outputs_total", "overwritten_inputs", "overwrite_expectation_met", "run_exit")}), flush=True)
    after = cm.verify_golden_directory(gold_dir)
    unchanged = after == before
    allpass = len(records) == len(SCEN) and all(
        r.get("run_exit") == "ok" and r.get("golden_check_status") == "pass"
        and r.get("conservation_ok") and r.get("overwrite_expectation_met")
        and r.get("verified_outputs_total") == r.get("produced")
        for r in records)
    doc = {
        "schema": "sgbm-v24-ai2-async-correctness-v1",
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "campaign": CAMPAIGN, "not_a_performance_result": True,
        "git_identity": git_id,
        "producer_exe_sha256": cm.sha256_file(cm.BUILD_AI2 / "ai2_fixed_rate_benchmark"),
        "custom_benchmark_sha256": cm.sha256_file(cm.BUILD_V24 / "custom_benchmark"),
        "golden_files": len(before), "golden_unchanged_after": unchanged,
        "all_runs_passed": allpass and unchanged,
        "overwrite_scenarios_triggered": {r["name"]: r.get("overwrite_expectation_met") for r in records},
        "runs": records,
    }
    (camp_dir / "async_correctness_summary.json").write_text(json.dumps(doc, indent=2) + "\n")
    print("ASYNC ALL PASS" if doc["all_runs_passed"] else "ASYNC HAS FAILURES")
    return 0 if doc["all_runs_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
