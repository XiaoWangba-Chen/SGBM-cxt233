#!/usr/bin/env python3
"""在板子上执行离线回放，并保存逐帧计时与资源开销。"""
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / 'custom' / ('results-' + time.strftime('%Y%m%d-%H%M%S'))
RESULTS.mkdir(exist_ok=True)


def sensors():
    values = {}
    for pattern in ('/sys/class/thermal/thermal_zone*/temp',
                    '/sys/devices/system/cpu/cpufreq/policy*/scaling_cur_freq'):
        import glob
        for name in glob.glob(pattern):
            try:
                values[name] = Path(name).read_text().strip()
            except OSError:
                pass
    return values


def percentile(values, q):
    a = sorted(values)
    i = (len(a) - 1) * q
    lo = int(i)
    hi = min(lo + 1, len(a) - 1)
    return a[lo] + (a[hi] - a[lo]) * (i - lo)


summary = []
for label, threads, scale, disparities, backend, paths in [
    ('opencv-816x608-t4-d128', 4, 1, 128, 'opencv', 3),
    ('custom3-scalar-816x608-t4-d128', 4, 1, 128, 'scalar', 3),
    ('custom3-neon-816x608-t4-d128', 4, 1, 128, 'neon', 3),
    ('custom5-neon-816x608-t4-d128', 4, 1, 128, 'neon', 5),
    ('opencv-408x304-t4-d64', 4, 0.5, 64, 'opencv', 3),
    ('custom3-neon-408x304-t4-d64', 4, 0.5, 64, 'neon', 3),
    ('custom5-neon-408x304-t4-d64', 4, 0.5, 64, 'neon', 5),
]:
    cmd = [str(ROOT / 'custom/build/custom_benchmark'), str(ROOT / 'data'),
           str(threads), str(scale), '5', '30', str(disparities), backend, str(paths)]
    before = sensors()
    started = time.monotonic()
    with (RESULTS / (label + '.csv')).open('w') as stdout, \
            (RESULTS / (label + '.log')).open('w') as stderr:
        p = subprocess.run(cmd, stdout=stdout, stderr=stderr,
                           env={**os.environ, 'ACE_UNAV_TRACE': 'summary'})
    log = (RESULTS / (label + '.log')).read_text()
    entry = dict(label=label, backend=backend, paths=paths, threads=threads, scale=scale, disparities=disparities,
                 command=cmd, exit_code=p.returncode, sensors_before=before,
                 sensors_after=sensors(), process_wall_s=time.monotonic() - started)
    if p.returncode:
        print(log, flush=True)
        raise SystemExit(p.returncode)
    rows = list(csv.DictReader((RESULTS / (label + '.csv')).open()))
    assert len(rows) == 30
    for key in ('processing_ms', 'submit_wait_ms', 'cpu_ms'):
        values = [float(r[key]) for r in rows]
        entry[key] = dict(mean=sum(values) / len(values), p50=percentile(values, .5),
                          p95=percentile(values, .95), maximum=max(values))
    cpu = sum(float(r['cpu_ms']) for r in rows)
    wall = sum(float(r['submit_wait_ms']) for r in rows)
    sampled = sum(int(r['sampled']) for r in rows)
    entry.update(peak_rss_mib=int(re.search(r'peak_rss_kib=(\d+)', log)[1]) / 1024,
                 cpu_percent_one_core=100 * cpu / wall,
                 cpu_percent_all_cores=100 * cpu / wall / os.cpu_count(),
                 serial_fps=30000 / wall,
                 matched_fraction=sum(int(r['matched']) for r in rows) / sampled,
                 valid_fraction=sum(int(r['valid']) for r in rows) / sampled,
                 frames=30, warmup=5)
    summary.append(entry)
    (RESULTS / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f"{label}: mean={entry['processing_ms']['mean']:.2f} ms "
          f"p95={entry['processing_ms']['p95']:.2f} ms "
          f"FPS={entry['serial_fps']:.2f} "
          f"CPU={entry['cpu_percent_one_core']:.1f}% "
          f"RSS={entry['peak_rss_mib']:.1f} MiB output={RESULTS}", flush=True)

metadata = {'uname': subprocess.check_output(['uname', '-a'], text=True),
            'cpu': subprocess.check_output(['lscpu'], text=True),
            'opencv_pkg_config': subprocess.check_output(['pkg-config', '--modversion', 'opencv4'], text=True),
            'compiler': subprocess.check_output(['g++', '--version'], text=True),
            'build_type': 'Release', 'cpu_count': os.cpu_count(),
            'notes': ['Read/decode/resize and calibration happen before timed frames.',
                      'processing_ms is the unchanged adapter timer: remap, two SGBM passes, LR check and 3D points.',
                      'submit_wait_ms adds submit, runtime scheduling, output consumer and wait.',
                      'CPU is process CPU time; 100% means one CPU core.',
                      'Peak RSS includes all 35 preloaded image pairs, SDK and OpenCV.',
                      'This is an isolated replay, without VIO/planning/camera capture.',
                      'Custom matching is serial; OpenCV thread count controls remap and OpenCV comparator matching. No common-library rebuild, CPU pinning or fixed clocks.',
                      'Stage4 worktree uncommitted source snapshot; experimental Stage4 switches remain OFF; baseline header switches retained.',
                      'Recording uses software-paired frames; no depth accuracy claim.']}
(RESULTS / 'environment.json').write_text(json.dumps(metadata, indent=2))
