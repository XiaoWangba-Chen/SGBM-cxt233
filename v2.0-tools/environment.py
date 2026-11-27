#!/usr/bin/env python3
import glob,json,subprocess,hashlib,os
from pathlib import Path
R=Path('/home/hzhy/sgbm-benchmark/rk3576-v2.0');O=R/'results/environment';O.mkdir(exist_ok=True)
cmds={'uname':['uname','-a'],'lscpu':['lscpu','-e'],'lscpu-full':['lscpu'],'cpuinfo':['cat','/proc/cpuinfo'],'memory':['cat','/proc/meminfo'],'free':['free','-h'],'release':['cat','/etc/os-release'],'swap':['swapon','--show'],'uptime':['uptime'],'groups':['id'],'libraries':['ldconfig','-p'],'compiler':['g++','--version'],'opencv':['pkg-config','--modversion','opencv4'],'clinfo':['clinfo'],'modules':['lsmod'],'processes':['ps','-eo','pid,comm,pcpu,pmem,args','--sort=-pcpu'],'opencl-probe':[str(R/'results/rk_opencl_probe')]}
meta={}
for name,cmd in cmds.items():
 try:
  p=subprocess.run(cmd,text=True,capture_output=True,timeout=30);meta[name]={'command':cmd,'exit':p.returncode};(O/(name+'.stdout')).write_text(p.stdout);(O/(name+'.stderr')).write_text(p.stderr)
 except Exception as e:meta[name]={'command':cmd,'error':str(e)}
paths=['/proc/device-tree/compatible','/proc/meminfo','/proc/loadavg','/proc/uptime','/etc/OpenCL/vendors/mali.icd']
for pat in ['/sys/devices/system/cpu/cpufreq/policy*/*','/sys/devices/system/cpu/cpu*/cache/index*/*','/sys/class/thermal/thermal_zone*/*','/sys/class/devfreq/*/*','/sys/block/zram0/*','/sys/module/mali*/version','/sys/kernel/debug/mali*/*']:
 paths+=glob.glob(pat)
state={}
for x in paths:
 p=Path(x)
 if p.is_dir():continue
 try:state[x]={'value':p.read_text().replace('\0',' ')}
 except Exception as e:state[x]={'error':str(e)}
(O/'sysfs.json').write_text(json.dumps(state,indent=2));(O/'commands.json').write_text(json.dumps(meta,indent=2))
(O/'source-sha256.json').write_text(json.dumps({str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (R/'v1.5/source').rglob('*') if p.is_file()},indent=2))

probe=R/"clinfo_rk.py"
if probe.exists():
 p=subprocess.run(["python3",str(probe)],capture_output=True,text=True)
 (O/"opencl-all-fields.stdout").write_text(p.stdout);(O/"opencl-all-fields.stderr").write_text(p.stderr);(O/"opencl-all-fields.exit").write_text(str(p.returncode))
