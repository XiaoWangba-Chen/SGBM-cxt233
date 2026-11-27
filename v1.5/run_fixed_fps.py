#!/usr/bin/env python3
"""V1.5 bounded 60-second fixed-rate trials for speed/balanced/memory candidates."""
import json, os
from pathlib import Path
import run_bench

R=Path(__file__).resolve().parent
variants=[
    ("speed_t256_wg64",R/"build-v15-stream/custom_benchmark",256,64),
    ("balanced_t128_wg128",R/"build-v15-stream/custom_benchmark",128,128),
    ("memory_t64_wg128",R/"build-v15-stream/custom_benchmark",64,128),
]
summary=[]
os.environ["SGBM_STREAM_RING"]="1"  # conservative measured configuration
for fps in (5,10,15):
    os.environ["SGBM_FIXED_FPS"]=str(fps)
    for name,binary,tile,wg in variants:
        os.environ["SGBM_STREAM_TILE"]=str(tile)
        run_bench.B=binary
        label=f"v15d-fixed{fps}-{name}-ring"
        e=run_bench.run(label,"gpu_stream",frames=60*fps,warmup=0,profile=True,
                        sgm_wg=wg,shared_workspace=True)
        summary.append({"variant":name,"tile":tile,"sgm_wg":wg,"ring":True,
          "target_fps":fps,"duration_s":60,"incoming_frames":60*fps,
          "completed_frames":60*fps-e["dropped_frames"],"dropped_frames":e["dropped_frames"],
          "completed_fps":e["completed_fps"],"cpu_percent_one_core":e["cpu_percent_one_core"],
          "cpu_ms_per_completed_frame":e["cpu_ms"]["mean"],
          "processing_mean_ms":e["processing_ms"]["mean"],
          "processing_p95_ms":e["processing_ms"]["p95"],
          "processing_p99_ms":e["processing_ms"]["p99"],
          "rss_mib":e["rss_mib"],"gpu_process_peak_mib":e["gpu_process_peak_mib"],
          "gpu_util_percent":e["gpu_util_percent"]})
out=R/"results"/"fixed-fps-v15-summary.json"
out.write_text(json.dumps(summary,indent=2))
print(out)
