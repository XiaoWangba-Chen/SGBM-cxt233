import glob,json,os,signal,time
from pathlib import Path
R=Path('/home/hzhy/sgbm-benchmark/rk3576-v2.0');O=R/'results'
while not (O/'TAIL_COMPLETE').exists():
 vals={p:int(Path(p).read_text()) for p in glob.glob('/sys/class/thermal/thermal_zone*/temp')}
 if max(vals.values(),default=0)>=100000:
  killed=[]
  for f in glob.glob('/proc/[0-9]*/cmdline'):
   try:
    cmd=Path(f).read_bytes().split(b'\0')
    if cmd and cmd[0] in [str(R/'build'/b/'custom_benchmark').encode() for b in ['gpu','cpu-base','cpu-combined']]:
     pid=int(f.split('/')[2]);os.kill(pid,signal.SIGTERM);killed.append(pid)
   except (OSError,ValueError):pass
  if killed:
   (O/'THERMAL_ABORT.json').write_text(json.dumps({'time':time.time(),'limit_millicelsius':100000,'temperatures':vals,'terminated_own_benchmarks':killed},indent=2));break
 time.sleep(1)
