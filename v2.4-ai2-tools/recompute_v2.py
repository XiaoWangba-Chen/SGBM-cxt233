#!/usr/bin/env python3
"""Offline recompute from raw outputs.csv / stdout.csv. Never averages quantiles.
Writes AI2_V24/AI2_V24_RECOMPUTE_V2.json. Reads only; old summaries untouched."""
import csv, hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CAMP = ROOT / "experiment-build/v2.4-ai2-results/campaigns"
EVIDENCE = {}


def evidence(path):
    data = path.read_bytes()
    EVIDENCE[str(path.relative_to(ROOT))] = {
        "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def q(vals, p):
    s = sorted(vals)
    if not s:
        return None
    f = (len(s) - 1) * p
    lo = int(f)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (f - lo)


def stats(v):
    return None if not v else {"count": len(v), "mean": sum(v) / len(v), "p50": q(v, .5),
                               "p95": q(v, .95), "p99": q(v, .99), "max": max(v)}


def load_run(rdir):
    prod = rdir / "producer"
    for name in ['producer_summary.json', 'phases.json', 'outputs.csv', 'inputs.csv']:
        evidence(prod / name)
    ps = json.loads((prod / "producer_summary.json").read_text())
    ph = {x["name"]: x for x in json.loads((prod / "phases.json").read_text())["snapshots"]}
    with (prod / "outputs.csv").open() as f:
        rows = list(csv.DictReader(f))
    return ps, ph, rows


def cond_summary(rdirs, label):
    age, proc, qw = [], [], []
    age_sup, age_drain = [], []
    cpu_ms = wall_s = 0.0
    produced = overwritten = supplied = 0
    measured_in = 0
    fps_nom = None
    drain_n = 0
    tails = []
    for rd in rdirs:
        ps, ph, rows = load_run(rd)
        p3, p4, p5 = ph["03_measured_supply_start"], ph["04_measured_supply_end"], ph["05_after_drain"]
        ml = ps["measured_ledger"]
        assert ps['total_conservation_ok'] and ps['measured_conservation_ok']
        assert ml['unknown_unproduced'] == 0 and ml['unfinished_at_end'] == 0
        assert sum(r['phase'] == 'measured' for r in rows) == ml['produced']
        produced += ml["produced"]; overwritten += ml["overwritten_in_pending"]; supplied += ml["supplied"]
        measured_in += ps["config"]["measured_inputs"]
        fps_nom = ps["config"]["fps"]
        cpu_ms += p5["cpu_proc_ms"] - p3["cpu_proc_ms"]
        wall_s += (p5["steady_ns"] - p3["steady_ns"]) / 1e9
        for r in rows:
            if r["phase"] != "measured":
                continue
            a = float(r["input_to_output_age_ms"])
            tails.append({"run": rd.name, "sequence": int(r['seq']),
                          "age_ms": a, "queue_wait_ms": float(r['queue_wait_ms']),
                          "processing_ms": float(r['processing_ms']),
                          "producer_lateness_ms": float(r['producer_lateness_ms']),
                          "estimated_start_after_supply_end": int(r['est_proc_start_ns']) > p4['steady_ns'],
                          "consumed_after_supply_end": int(r['consume_ns']) > p4['steady_ns']})
            age.append(a); proc.append(float(r["processing_ms"])); qw.append(float(r["queue_wait_ms"]))
            if int(r["est_proc_start_ns"]) > p4["steady_ns"]:
                age_drain.append(a); drain_n += 1
            else:
                age_sup.append(a)
    nominal_s = sum(json.loads((rd / "producer/producer_summary.json").read_text())["measured_metrics"]["nominal_supply_window_s"] for rd in rdirs)
    return {
        "label": label, "legs": len(rdirs), "supplied": supplied, "overwritten": overwritten, "produced": produced,
        "pooled_from_raw_outputs_csv": True,
        "age_ms": stats(age), "processing_ms": stats(proc), "queue_wait_ms": stats(qw),
        "age_ms_started_during_supply": stats(age_sup),
        "age_ms_started_in_end_drain": stats(age_drain), "outputs_started_in_end_drain": drain_n,
        "fps_nominal_supply_window": produced / nominal_s,
        "fps_completion_window": produced / wall_s,
        "supply_rate_fps": fps_nom,
        "cumulative_cpu_ms": cpu_ms, "cumulative_completion_wall_s": wall_s,
        "cpu_cores_equiv_cumulative": (cpu_ms / 1000.0) / wall_s,
        "cpu_ms_per_produced_cumulative": cpu_ms / produced if produced else None,
        "ratio_method": "sum(cpu_ms)/sum(wall) and sum(cpu_ms)/sum(produced) over legs; no per-run ratio averaging",
        "window_notes": "completion window includes end-drain; CPU delta p3..p5 may include warmup tail (warmup-phase inputs still queued across the boundary) and drain-period work; outputs attributed by measured phase of the input sequence.",
        "largest_age_outputs": sorted(tails, key=lambda r: r['age_ms'], reverse=True)[:8],
        "split_note": "start split uses est_proc_start_ns (consume minus processing duration); not a separately instrumented GPU/adapter start timestamp",
        "golden_check_status_in_historical_c07_c08": "not_run",
    }


def main():
    out = {"schema": "sgbm-v24-ai2-recompute-v2", "fixed_rate_abba": {}, "fixed_rate_explore": {}, "memory": {}, "launches": {}}
    for cdir in sorted(CAMP.glob("c08-fixed-abba-*")):
        runs = sorted((cdir / "runs").iterdir())
        by = {}
        for rd in runs:
            leg = rd.name.split("-")[2]  # fixed-abba-A1-...
            by.setdefault(leg[0], []).append(rd)
        labels = {k: v[0].name.split("-", 4)[-1] for k, v in by.items()}
        out["fixed_rate_abba"][cdir.name] = {k: cond_summary(v, labels[k]) for k, v in sorted(by.items())}
    for cdir in sorted(CAMP.glob("c07-fixed-explore-*")):
        out["fixed_rate_explore"][cdir.name] = {rd.name: cond_summary([rd], rd.name) for rd in sorted((cdir / "runs").iterdir())}
    # Memory ledger from c04/c05 stdout.csv (workspace fields are capacity counters)
    for cdir in sorted(CAMP.glob("c0[45]-*")):
        for rd in sorted((cdir / "runs").iterdir()):
            md = json.loads((rd / "metadata.json").read_text())
            evidence(rd / 'metadata.json')
            evidence(rd / 'stdout.csv')
            v24 = (md.get("active_config_observed") or {}).get("v24_active_config") or {}
            lines = (rd / "stdout.csv").read_text(errors="replace").splitlines()
            h = next(i for i, l in enumerate(lines) if l.startswith("frame,processing_ms,"))
            n = len(lines[h].split(","))
            rows = list(csv.DictReader([lines[h]] + [l for l in lines[h + 1:] if l.split(",")[0].isdigit() and len(l.split(",")) == n]))
            r0 = rows[0]
            ov = v24.get("overlap", 0) == 1
            cpu = int(float(r0["cpu_workspace_bytes"])) if r0.get("cpu_workspace_bytes") not in (None, "") else None
            spk = int(float(r0["speckle_workspace_bytes"])) if r0.get("speckle_workspace_bytes") not in (None, "") else None
            L, R = int(float(r0["left_launches"])), int(float(r0["right_launches"]))
            cov = None if cpu is None else (cpu + (spk or 0) if ov else cpu)
            out["launches"][f"{cdir.name}/{rd.name}"] = {"left": L, "right": R, "total": L + R}
            out["memory"][f"{cdir.name}/{rd.name}"] = {
                "overlap": ov, "matcher_inclusive_bytes": cpu, "speckle_bytes": spk,
                "speckle_relation": "external_addend" if ov else "included_subset",
                "covered_unique_capacity_bytes": cov, "covered_unique_capacity_mib": None if cov is None else cov / 1048576,
                "meaning": "persistent vector capacity counters, not resident RSS"}
    p0, p3 = 7210496, 5722112
    out["memory_reduction_P0_to_P1_P3"] = {"bytes_saved": p0 - p3, "fraction": (p0 - p3) / p0,
                                          "mib_saved": (p0 - p3) / 1048576}
    out['raw_evidence'] = EVIDENCE
    out['historical_raw_files_modified'] = False
    dst = ROOT / "AI2_V24/AI2_V24_RECOMPUTE_V2.json"
    dst.write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", dst)
    for k, v in out["fixed_rate_abba"].items():
        for leg, s in v.items():
            print(k, leg, s["label"], "produced", s["produced"], "ageP99", round(s["age_ms"]["p99"], 3),
                  "nomFPS", round(s["fps_nominal_supply_window"], 3), "complFPS", round(s["fps_completion_window"], 3),
                  "cores", round(s["cpu_cores_equiv_cumulative"], 3), "cpu/prod", round(s["cpu_ms_per_produced_cumulative"], 2),
                  "drainN", s["outputs_started_in_end_drain"])


if __name__ == "__main__":
    main()
