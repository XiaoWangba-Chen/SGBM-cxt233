#!/usr/bin/env python3
"""Bounded latest-frame-rate trials; each timed input is either submitted or counted dropped."""
import json, os
from pathlib import Path
import run_bench

R=Path(__file__).resolve().parent
variants=[
    ("opencv",R/"build/custom_benchmark","opencv"),
    ("avx2",R/"build/custom_benchmark","avx2"),
    ("v13_clsgm_wta",R/"build/custom_benchmark","clsgm_wta"),
    ("v14a_gpu_features",R/"build/custom_benchmark","gpu_features"),
    ("v14b_gpu_features_shared",R/"build-shared/custom_benchmark","gpu_features"),
    ("v14c_gpu_features_shared_reuse",R/"build-shared-reuse/custom_benchmark","gpu_features"),
]
summary=[]
for fps in (5,10,15):
    os.environ["SGBM_FIXED_FPS"]=str(fps)
    for name,binary,backend in variants:
        run_bench.B=binary
        label=f"fixed{fps}-{name}"
        e=run_bench.run(label,backend,frames=35,warmup=0,profile=True)
        summary.append({"variant":name,"target_fps":fps,"incoming_frames":35,
          "completed_frames":35-e["dropped_frames"],"dropped_frames":e["dropped_frames"],
          "completed_fps":e["completed_fps"],"cpu_percent_one_core":e["cpu_percent_one_core"],
          "cpu_ms_per_completed_frame":e["cpu_ms"]["mean"],"processing_mean_ms":e["processing_ms"]["mean"],
          "processing_p95_ms":e["processing_ms"]["p95"],"rss_mib":e["rss_mib"],
          "gpu_process_peak_mib":e["gpu_process_peak_mib"],"gpu_util_percent":e["gpu_util_percent"]})
out=R/"results"/"fixed-fps-summary.json"
out.write_text(json.dumps(summary,indent=2))
print(out)
