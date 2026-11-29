#!/usr/bin/env python3
"""Aggregate and cross-check all V2.4 AI2 acceptance, ABBA ablation, Profile=1 diagnostic,
resource/smaps, fixed-rate producer, and OpenCV comparison runs into AI2_V24/ master JSONs.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))
import ai2_common as cm


def pool_fixed_abba(camp_summary: dict[str, Any]) -> dict[str, Any]:
    runs_by_leg = {r["leg"]: r for r in camp_summary["runs"]}

    def agg_pair(l1: str, l2: str) -> dict[str, Any]:
        r1, r2 = runs_by_leg[l1], runs_by_leg[l2]
        ml1, ml2 = r1["measured_ledger"], r2["measured_ledger"]
        mm1, mm2 = r1["measured_metrics"], r2["measured_metrics"]
        tot_prod = ml1["produced"] + ml2["produced"]
        tot_cpu = mm1["period_cpu_proc_ms"] + mm2["period_cpu_proc_ms"]
        tot_wall = mm1["steady_completion_wall_s"] + mm2["steady_completion_wall_s"]
        return {
            "label": r1["label"],
            "planned": ml1["planned"] + ml2["planned"],
            "supplied": ml1["supplied"] + ml2["supplied"],
            "accepted": ml1["accepted"] + ml2["accepted"],
            "overwritten": ml1["overwritten_in_pending"] + ml2["overwritten_in_pending"],
            "produced": tot_prod,
            "failed": ml1["processing_failed"] + ml2["processing_failed"],
            "consumer_rejected": ml1["consumer_rejected"] + ml2["consumer_rejected"],
            "unfinished": ml1["unfinished_at_end"] + ml2["unfinished_at_end"],
            "conservation_ok": r1["measured_conservation_ok"] and r2["measured_conservation_ok"],
            "out_fps_mean": (mm1["output_fps_over_completion_window"] + mm2["output_fps_over_completion_window"]) / 2.0,
            "out_fps_nominal_mean": (mm1["output_fps_over_nominal_supply_window"] + mm2["output_fps_over_nominal_supply_window"]) / 2.0,
            "proc_mean_ms": (mm1["processing_ms"]["mean"] + mm2["processing_ms"]["mean"]) / 2.0,
            "proc_p95_ms": (mm1["processing_ms"]["p95"] + mm2["processing_ms"]["p95"]) / 2.0,
            "proc_p99_ms": (mm1["processing_ms"]["p99"] + mm2["processing_ms"]["p99"]) / 2.0,
            "age_exp_p50_ms": (mm1["input_to_output_age_exposure_ms"]["p50"] + mm2["input_to_output_age_exposure_ms"]["p50"]) / 2.0,
            "age_exp_p95_ms": (mm1["input_to_output_age_exposure_ms"]["p95"] + mm2["input_to_output_age_exposure_ms"]["p95"]) / 2.0,
            "age_exp_p99_ms": (mm1["input_to_output_age_exposure_ms"]["p99"] + mm2["input_to_output_age_exposure_ms"]["p99"]) / 2.0,
            "lateness_p95_ms": max(mm1["producer_lateness_ms"]["p95"], mm2["producer_lateness_ms"]["p95"]),
            "lateness_p99_ms": max(mm1["producer_lateness_ms"]["p99"], mm2["producer_lateness_ms"]["p99"]),
            "cpu_cores_equiv": (tot_cpu / 1000.0) / tot_wall if tot_wall > 0 else 0.0,
            "cpu_ms_per_produced": tot_cpu / tot_prod if tot_prod > 0 else None,
            "period_vcsw": mm1["period_voluntary_cs"] + mm2["period_voluntary_cs"],
            "period_ivcsw": mm1["period_involuntary_cs"] + mm2["period_involuntary_cs"],
            "peak_rss_mib_max": round(max(mm1["peak_rss_kib_ru_maxrss"], mm2["peak_rss_kib_ru_maxrss"]) / 1024.0, 3),
            "sampled_pss_mib_max": round(
                max(
                    r1["external_telemetry"]["sampled_max_pss_kib_not_exact_peak"] or mm1["steady_end_pss_kib_sampled"],
                    r2["external_telemetry"]["sampled_max_pss_kib_not_exact_peak"] or mm2["steady_end_pss_kib_sampled"],
                )
                / 1024.0,
                3,
            ),
            "device_mib": round(max(mm1["device_bytes_max"], mm2["device_bytes_max"]) / (1024.0 ** 2), 3),
        }

    pa = agg_pair("A1", "A2")
    pb = agg_pair("B1", "B2")
    return {"A": pa, "B": pb}


def extract_telemetry_bounds(camp_dir: Path) -> dict[str, Any]:
    cpu_mhz, igpu_mhz, nv_gfx, nv_temp, tz_max, busy_pct = [], [], [], [], [], []
    gpu_holders = set()
    nv_apps = set()
    for tf in sorted(camp_dir.glob("runs/*/telemetry.json")):
        td = json.loads(tf.read_text())
        if td.get("host_cpu_busy_pct_over_run") is not None:
            busy_pct.append(td["host_cpu_busy_pct_over_run"])
        for s in td.get("samples", []):
            h = s.get("host", {})
            if "pcore_0_11_mhz_mean" in h:
                cpu_mhz.append(h["pcore_0_11_mhz_mean"])
            if "intel_igpu" in h and "gt_act_mhz" in h["intel_igpu"]:
                igpu_mhz.append(h["intel_igpu"]["gt_act_mhz"])
            if "nvidia" in h:
                nv = h["nvidia"]
                if isinstance(nv.get("gfx_mhz"), (int, float)):
                    nv_gfx.append(nv["gfx_mhz"])
                if isinstance(nv.get("temp_c"), (int, float)):
                    nv_temp.append(nv["temp_c"])
            if "thermal_c" in h and h["thermal_c"]:
                tz_max.append(max(h["thermal_c"].values()))
    for cf in sorted(camp_dir.glob("runs/*/contention_*.json")):
        cd = json.loads(cf.read_text())
        for h in cd.get("accessible_gpu_fd_holders", []):
            gpu_holders.add(f"{h['comm']}({','.join(h['devices'])})")
        for a in cd.get("nvidia_compute_apps", []):
            nv_apps.add(a["raw"])
    return {
        "pcore_mhz_range": [min(cpu_mhz), max(cpu_mhz)] if cpu_mhz else None,
        "intel_gt_act_mhz_range": [min(igpu_mhz), max(igpu_mhz)] if igpu_mhz else None,
        "nvidia_gfx_mhz_range": [min(nv_gfx), max(nv_gfx)] if nv_gfx else None,
        "nvidia_temp_c_range": [min(nv_temp), max(nv_temp)] if nv_temp else None,
        "thermal_max_c_range": [min(tz_max), max(tz_max)] if tz_max else None,
        "host_cpu_busy_pct_range": [min(busy_pct), max(busy_pct)] if busy_pct else None,
        "observed_accessible_gpu_fd_holders": sorted(gpu_holders),
        "observed_nvidia_compute_apps": sorted(nv_apps),
    }


def main() -> None:
    res_root = cm.OUT_DEFAULT
    ai2_doc_dir = cm.ROOT / "AI2_V24"
    ai2_doc_dir.mkdir(parents=True, exist_ok=True)

    master: dict[str, Any] = {
        "git_head_G": "06aa4926455d2cc5c6f16be3e70731bd96e055d3",
        "ai1_freeze_F": "a4c558619349c0f5ff14314042953eb2252c2abc",
        "base_freeze": "ca92e15352be967508c3fc567cc737e8ebc4736d",
        "v23_baseline_commit": "3035646ed035f3601e59a4f30abcaf7a8f53329f",
        "build_manifest": json.loads((res_root / "BUILD_MANIFEST.json").read_text()),
        "gpu_acceptance": json.loads((res_root / "GPU_ACCEPTANCE.json").read_text()),
        "v23_crosscheck": json.loads((res_root / "V23_CROSSCHECK.json").read_text()),
        "screens": {},
        "abba_campaigns": {},
        "fixed_explore": {},
        "fixed_abba": {},
        "excluded_interrupted_campaigns": [
            {
                "campaign_id": "c02-formal70-abba-RTX-V23-vs-P0",
                "reason": "Stopped after leg A1 before V2.3 CSV optional-column compatibility fix; preserved raw on disk and excluded from all performance tables; superseded by full 4-leg c02r1-formal70-abba-RTX-V23-vs-P0.",
                "path": str(res_root / "campaigns/c02-formal70-abba-RTX-V23-vs-P0"),
            }
        ],
        "resource_smaps_samples": {},
        "serial_paced_diagnostic": {},
    }

    for sp in sorted((res_root / "campaigns").glob("*/screen_summary.json")):
        d = json.loads(sp.read_text())
        d["telemetry_bounds"] = extract_telemetry_bounds(sp.parent)
        master["screens"][d["campaign_id"]] = d

    for ap in sorted((res_root / "campaigns").glob("*/abba_summary.json")):
        d = json.loads(ap.read_text())
        d["telemetry_bounds"] = extract_telemetry_bounds(ap.parent)
        master["abba_campaigns"][d["campaign_id"]] = d

    for fp in sorted((res_root / "campaigns").glob("*/fixed_rate_campaign_summary.json")):
        d = json.loads(fp.read_text())
        d["telemetry_bounds"] = extract_telemetry_bounds(fp.parent)
        if d["mode"] == "exploration":
            master["fixed_explore"][d["campaign_id"]] = d
        else:
            d["pooled_abba"] = pool_fixed_abba(d)
            master["fixed_abba"][d["campaign_id"]] = d

    # Representative smaps + phase breakdowns across backends/variants
    rep_smaps = {
        "RTX_P0_525": res_root / "campaigns/c04-final525-abba-RTX-P0-vs-P3/runs/A1-RTX-P0_J8_T32_R1-w50-n525",
        "RTX_P1_525": res_root / "campaigns/c04-final525-abba-RTX-P0-vs-P1/runs/B1-RTX-P1_J8_T32_R1-w50-n525",
        "RTX_P3_525": res_root / "campaigns/c04-final525-abba-RTX-P0-vs-P3/runs/B1-RTX-P3_J8_T32_R1-w50-n525",
        "RTX_P3_T64_525": res_root / "campaigns/c04-final525-abba-RTX-P3-T32-vs-T64/runs/B1-RTX-P3_J8_T64_R1_WG16-w50-n525",
        "RTX_P3_T16_70": res_root / "campaigns/c05-supp70-abba-RTX-P3-T32-vs-T16/runs/B1-RTX-P3_J8_T16_R1_WG16-w5-n70",
        "Intel_P0_525": res_root / "campaigns/c04-final525-abba-Intel-P0-vs-P3/runs/A1-Intel-P0_J8_T32_R1-w50-n525",
        "Intel_P3_J8_525": res_root / "campaigns/c04-final525-abba-Intel-P0-vs-P3/runs/B1-Intel-P3_J8_T32_R1-w50-n525",
        "Intel_P3_J5_70": res_root / "campaigns/c05-supp70-abba-Intel-P3-J8-vs-J5/runs/B1-Intel-P3_J5_T32_R1_WG16-w5-n70",
        "Intel_P3_T16_70": res_root / "campaigns/c05-supp70-abba-Intel-P3-T32-vs-T16/runs/B1-Intel-P3_J8_T16_R1_WG16-w5-n70",
        "OpenCV_4T_525": res_root / "campaigns/c06-opencv-abba525-RTX-P3-T32/runs/A1-CPU-OpenCV_3WAY_4T-w50-n525",
    }
    for key, rdir in rep_smaps.items():
        summ = json.loads((rdir / "summary.json").read_text())
        sbd = json.loads((rdir / "smaps_breakdown.json").read_text()) if (rdir / "smaps_breakdown.json").is_file() else None
        master["resource_smaps_samples"][key] = {
            "folder": str(rdir),
            "device_mib": summ["device_mib"],
            "device_bytes": summ["device_bytes"],
            "cpu_workspace_bytes": summ["cpu_workspace_bytes"],
            "speckle_workspace_bytes": summ["speckle_workspace_bytes"],
            "peak_rss_mib": summ["peak_rss_mib"],
            "sampled_max_pss_mib_not_exact_peak": summ["sampled_max_pss_mib_not_exact_peak"],
            "process_user_s": summ["process_user_s"],
            "process_sys_s": summ["process_sys_s"],
            "steady_state_totals": summ["steady_state_totals"],
            "phase_wall_ms": summ["phase_wall_ms"],
            "smaps_breakdown": sbd,
        }

    # In-process exact phase breakdown from fixed-rate producer runs (RTX P0, RTX P3, Intel P3, OpenCV 4T at 10 FPS)
    inproc_phases = {}
    for label, pdir in [
        ("RTX_P0_10fps", res_root / "campaigns/c07-fixed-explore-RTX-5-10-15-20fps/runs/fixed-explore-00-RTX-P0_J8_T32_R1-fps10/producer"),
        ("RTX_P3_10fps", res_root / "campaigns/c07-fixed-explore-RTX-5-10-15-20fps/runs/fixed-explore-02-RTX-P3_J8_T32_R1-fps10/producer"),
        ("Intel_P3_10fps", res_root / "campaigns/c07-fixed-explore-Intel-5-10-15-20fps/runs/fixed-explore-01-Intel-P3_J8_T32_R1-fps10/producer"),
        ("OpenCV_4T_10fps", res_root / "campaigns/c07-fixed-explore-RTX-5-10-15-20fps/runs/fixed-explore-04-CPU-OpenCV_3WAY_4T-fps10/producer"),
    ]:
        ps = json.loads((pdir / "producer_summary.json").read_text())
        ph = json.loads((pdir / "phases.json").read_text())
        sbd = json.loads((pdir / "steady_smaps_breakdown.json").read_text())
        inproc_phases[label] = {
            "phase_breakdown": ps["phase_breakdown"],
            "snapshots": ph["snapshots"],
            "steady_smaps_breakdown": sbd,
        }
    master["inprocess_phase_profiles"] = inproc_phases

    # Legacy serial paced diagnostic summary
    paced_dir = res_root / "campaigns/c09-legacy-serial-paced-serial-paced-diagnostic/runs"
    for pf in sorted(paced_dir.glob("*/summary.json")):
        d = json.loads(pf.read_text())
        err_txt = (pf.parent / "stderr.log").read_text(errors="replace")
        paced_line = next((l for l in err_txt.splitlines() if l.startswith("fixed_fps_summary ")), "")
        master["serial_paced_diagnostic"][pf.parent.name] = {
            "completed_measured_rows": d["frames"],
            "processing_mean_ms": d["processing_ms"]["mean"],
            "stderr_fixed_fps_summary": paced_line,
        }

    master_path = ai2_doc_dir / "AI2_V24_MASTER_METRICS.json"
    master_path.write_text(json.dumps(master, indent=2) + "\n")

    # Build SHA256 evidence index over key artifacts in experiment-build/v2.4-ai2-results
    key_files = [
        res_root / "BUILD_MANIFEST.json",
        res_root / "AI1_SAFETY_VERIFICATION.json",
        res_root / "GPU_VERIFY_MATRIX.json",
        res_root / "GPU_EXTRA_CONFIG_VERIFY.json",
        res_root / "V23_CROSSCHECK.json",
        res_root / "GPU_ACCEPTANCE.json",
    ]
    key_files.extend(sorted((res_root / "gpu-environment-check").glob("*.json")))
    key_files.extend(sorted((res_root / "campaigns").glob("*/*summary.json")))

    index_entries = []
    for kf in key_files:
        if kf.is_file():
            index_entries.append(
                {
                    "relative_to_worktree": str(kf.relative_to(cm.ROOT)),
                    "bytes": kf.stat().st_size,
                    "sha256": cm.sha256_file(kf),
                }
            )
    (ai2_doc_dir / "AI2_V24_EVIDENCE_INDEX.json").write_text(
        json.dumps(
            {
                "git_head_G": master["git_head_G"],
                "results_root": str(res_root),
                "indexed_summary_files_count": len(index_entries),
                "entries": index_entries,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Wrote {master_path} and AI2_V24_EVIDENCE_INDEX.json ({len(index_entries)} files)", flush=True)


if __name__ == "__main__":
    main()
