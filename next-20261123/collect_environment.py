#!/usr/bin/env python3
from pathlib import Path
import glob, hashlib, json, os, subprocess
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'evidence';OUT.mkdir(exist_ok=True)
def capture(name,cmd):
    p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    (OUT/name).write_text(p.stdout);return p.returncode
for name,cmd in [('uname.txt',['uname','-a']),('lscpu.txt',['lscpu']),('compiler.txt',['g++','--version']),('opencv-version.txt',['pkg-config','--modversion','opencv4']),('processes.txt',['ps','-eo','pid,comm,pcpu,args','--sort=-pcpu'])]:capture(name,cmd)
state={}
for pattern in ['/sys/devices/system/cpu/cpufreq/policy*/*','/sys/class/thermal/thermal_zone*/type','/sys/class/thermal/thermal_zone*/temp','/sys/class/thermal/thermal_zone*/trip_point*','/proc/sys/kernel/perf_event_paranoid','/proc/device-tree/compatible']:
 for p in glob.glob(pattern):
  try:state[p]=Path(p).read_text().replace('\x00',' ')
  except OSError:pass
(OUT/'state.json').write_text(json.dumps(state,indent=2))
for build in ['base','bt16','cache','fuse','window','combined']:
 binary=ROOT/f'build-{build}/custom_benchmark'
 data={}
 for file in [binary,ROOT/f'build-{build}/custom_sgbm_test',ROOT/f'build-{build}/custom_sgbm_neon_test',ROOT/f'build-{build}/sgm_micro',ROOT/f'build-{build}/libcustom_sgbm.a']:
  data[file.name]=hashlib.sha256(file.read_bytes()).hexdigest()
 data['compile_commands']=json.loads((ROOT/f'build-{build}/compile_commands.json').read_text())
 (OUT/f'{build}-provenance.json').write_text(json.dumps(data,indent=2))
 if build in ['base','bt16','combined']:
  capture(f'assembly-{build}.txt',['objdump','-dCS',str(ROOT/f'build-{build}/sgm_micro')])
  capture(f'assembly-matcher-{build}.txt',['objdump','-dCS',str(ROOT/f'build-{build}/libcustom_sgbm.a')])
 env={**os.environ,'ACE_UNAV_TRACE':'summary','SGBM_BUILD_INFO':'1','SGBM_DISPATCH_TRACE':'1','OPENBLAS_NUM_THREADS':'1'}
 p=subprocess.run(['taskset','-c','4-7',str(binary),str(ROOT.parent/'data'),'1','0.5','0','1','64','neon','3','1'],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
 (OUT/f'{build}-dispatch-buildinfo.txt').write_text(p.stdout)
capture('perf-hardware.txt',['perf','stat','-e','cycles,instructions,cache-references,cache-misses','taskset','-c','4-7',str(ROOT/'build-base/sgm_micro')])
capture('perf-software.txt',['perf','stat','-e','task-clock,context-switches,cpu-migrations,page-faults','taskset','-c','4-7',str(ROOT/'build-base/sgm_micro')])
# Save the compiler vectorization report without replacing any tested object or executable.
base=json.loads((ROOT/'build-base/compile_commands.json').read_text())
import shlex
for entry in base:
 if entry['file'].endswith('/custom_sgbm.cpp'):
  args=shlex.split(entry['command']);at=args.index('-o');args[at+1]=str(OUT/'vector-report.o')
  args.insert(1,'-fopt-info-vec-optimized='+str(OUT/'vectorization.txt'))
  capture('vectorization-command.txt',args)
  (OUT/'vector-report.o').unlink(missing_ok=True)
  break
