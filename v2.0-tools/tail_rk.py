import time,subprocess,json
from pathlib import Path
R=Path('/home/hzhy/sgbm-benchmark/rk3576-v2.0');O=R/'results'
while not (O/'SUITE_COMPLETE').exists():time.sleep(5)
# All timed benchmark jobs have finished before compiling these isolated probes.
def execute(name,cmd):
 with (O/(name+'.stdout')).open('w') as out,(O/(name+'.stderr')).open('w') as err:
  p=subprocess.run(cmd,cwd=R,stdout=out,stderr=err)
 (O/(name+'.exit')).write_text(str(p.returncode))
 if p.returncode:raise RuntimeError(name+' failed')
execute('cmake-final-build',['cmake','--build','build/gpu','-j2'])
execute('ctest-final',['ctest','--test-dir','build/gpu','--output-on-failure'])
execute('final-environment',['python3','environment.py'])
execute('transfer-build',['g++','-O2','-std=c++17','-Iinclude','transfer_rk.cpp','/lib/aarch64-linux-gnu/libOpenCL.so.1','-o','results/transfer_rk'])
execute('transfer',['./results/transfer_rk'])
cmd='g++ -O3 -DNDEBUG -std=c++17 -Iinclude -Iv1.5/source $(pkg-config --cflags opencv4) memory_rk.cpp build/gpu/libcustom_sgbm.a /lib/aarch64-linux-gnu/libOpenCL.so.1 $(pkg-config --libs opencv4) -pthread -o results/memory_rk'
execute('memory-build',['bash','-c',cmd])
execute('buffer-trace-build',['g++','-O2','-std=c++17','-fPIC','-shared','-Iinclude','buffer_trace.cpp','-ldl','-o','results/buffer_trace.so'])
for tile in [32,64,128,256,608]:execute('memory-t'+str(tile),['env','LD_PRELOAD='+str(O/'buffer_trace.so'),'./results/memory_rk','/home/hzhy/sgbm-benchmark/next-20261123/data-hover35',str(tile)])
from run_rk import run
q=O/'q4-opencv';q.mkdir(exist_ok=True)
run('q4-opencv',backend='opencv',threads=2,frames=35,warmup=0,q4=q)
equal=json.loads((O/'equal-fps-gpu-balance.json').read_text())
run('equal-fps-opencv-big',backend='opencv',threads=2,affinity='4-7',frames=equal['frames_requested'],warmup=0,fps=equal['fps'])
execute('wta-correctness',['./build/gpu/wta_correctness'])
# Verify the actual fixed-rate feed duration, independently of process startup.
import math
for path in sorted(O.glob('*.json')):
 try:meta=json.loads(path.read_text())
 except (ValueError,OSError):continue
 if not isinstance(meta,dict) or not meta.get('fps') or meta.get('exit_code')!=0:continue
 label=meta['label'];log=(O/(label+'.log')).read_text()
 import re
 match=re.search(r'fixed_fps_summary .*wall_s=([0-9.e+-]+) completed_fps=([0-9.e+-]+)',log)
 if not match:raise RuntimeError(label+' missing actual feed duration')
 wall=float(match[1]);meta['feed_wall_s']=wall;meta['completed_fps']=meta['frames_completed']/wall
 path.write_text(json.dumps(meta,indent=2))
 if wall<60:
  archive=O/'short-duration-fixed';archive.mkdir(exist_ok=True)
  for suffix in ['.json','.csv','.log','.telemetry.json']:(O/(label+suffix)).rename(archive/(label+suffix))
  kw={k:meta[k] for k in ['backend','threads','affinity','tile','wg','mode','fps','ring','binary']}
  run(label,**kw,frames=math.ceil(60*meta['fps'])+1,warmup=0)
(O/'TAIL_COMPLETE').write_text('complete\n')
