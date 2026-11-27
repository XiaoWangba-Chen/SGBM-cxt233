"""Finish the current NEON run, then prioritize deployment decision evidence."""
import glob,json,math,os,signal,subprocess,time
from pathlib import Path
from run_rk import R,O,run,main
old_scheduler=3179
print('Waiting for current formal NEON to finish; no simultaneous timed jobs',flush=True)
while True:
 try:
  neon=json.loads((O/'formal-neon-best.json').read_text());break
 except (OSError,ValueError):time.sleep(.25)
if neon.get('exit_code')!=0 or neon.get('frames_completed')!=525:raise RuntimeError('NEON formal did not finish successfully')
# Stop only the old V2 scheduler; preserve the completed run and archive any
# newly started next run before executing the priority sequence.
try:
 cmd=Path(f'/proc/{old_scheduler}/cmdline').read_bytes()
 if b'run_rk.py' not in cmd:raise RuntimeError('Scheduler PID no longer matches')
 os.kill(old_scheduler,signal.SIGSTOP)
except FileNotFoundError:raise RuntimeError('Old scheduler vanished unexpectedly')
time.sleep(.25)
killed=[]
for file in glob.glob('/proc/[0-9]*/cmdline'):
 try:
  argv=Path(file).read_bytes().split(b'\0')
  if argv and argv[0] in [str(R/'build'/b/'custom_benchmark').encode() for b in ['gpu','cpu-base','cpu-combined']]:
   pid=int(file.split('/')[2]);os.kill(pid,signal.SIGTERM);killed.append(pid)
 except (OSError,ValueError):pass
os.kill(old_scheduler,signal.SIGKILL)
time.sleep(1)
archive=O/'interrupted-priority-switch';archive.mkdir(exist_ok=True)
for label in ['formal-gpu-speed','formal-gpu-memory','formal-gpu-balance']:
 if not (O/(label+'.json')).exists():
  for path in O.glob(label+'.*'):path.rename(archive/path.name)
(archive/'reason.json').write_text(json.dumps({'time':time.time(),'reason':'User requested important tests first; finished NEON before replacing scheduler; preserved interrupted next-job raw files','terminated_own_benchmark_pids':killed},indent=2))
chosen=json.loads((O/'chosen.json').read_text());gpu=chosen['balance']
gkw=dict(backend='gpu_stream',threads=4,affinity='4-7',tile=gpu['tile'],wg=gpu['wg'])
okw=dict(backend='opencv',threads=2,affinity=None)
nkw={k:neon[k] for k in ['backend','threads','affinity','mode','binary']}
print('PRIORITY 1: WTA edge cases',flush=True)
with (O/'wta-priority.stdout').open('w') as out,(O/'wta-priority.stderr').open('w') as err:
 p=subprocess.run([str(R/'build/gpu/wta_correctness')],stdout=out,stderr=err)
(O/'wta-priority.exit').write_text(str(p.returncode))
if p.returncode:raise RuntimeError('WTA correctness failed')
print('PRIORITY 2: 70-frame best GPU preview, explicitly not formal 525 frames',flush=True)
g=run('priority-gpu-preview',**gkw,frames=70,warmup=5)
q=O/'q4-opencv';q.mkdir(exist_ok=True)
run('q4-opencv',**okw,frames=35,warmup=0,q4=q)
print('PRIORITY 3: 5FPS overload and equal attainable FPS CPU budget',flush=True)
for name,kw in [('opencv-best',okw),('gpu-balance',gkw),('neon-best',nkw)]:run('fixed5-'+name,**kw,frames=300,warmup=0,fps=5)
fps=min(5,.8*min(load['completed_fps'] for load in [json.loads((O/'formal-opencv-best.json').read_text()),neon,g]))
for name,kw in [('gpu-balance',gkw),('opencv-big',dict(backend='opencv',threads=2,affinity='4-7')),('opencv-best',okw),('neon-best',nkw)]:run('equal-fps-'+name,**kw,frames=math.ceil(60*fps)+1,warmup=0,fps=fps)
print('PRIORITY 4: 5-minute continuous best GPU validation',flush=True)
frames=math.ceil(300*g['completed_fps']*1.15)
for attempt in range(5):
 result=run('stability300-gpu-balance',**gkw,frames=frames,warmup=0)
 if result['wall_s']>=300 and result['metrics']['submit_wait_ms']['mean']*result['frames_completed']/1000>=300:break
 short=O/'short-duration-stability';short.mkdir(exist_ok=True)
 frames=math.ceil(frames*300/result['wall_s']*1.15)
 for suffix in ['.json','.csv','.log','.telemetry.json']:(O/('stability300-gpu-balance'+suffix)).rename(short/('stability300-gpu-balance.priority'+str(attempt)+suffix))
else:raise RuntimeError('GPU stability duration insufficient')
(O/'PRIORITY_COMPLETE').write_text('70-frame GPU preview (not formal), WTA, OpenCV quality output, 5FPS overload, equal FPS, GPU >=300s completed\n')
print('Priority decision evidence complete; full best GPU 525-frame formal next',flush=True)
run('formal-gpu-speed',**gkw,frames=525,warmup=50)
print('Resuming remaining V2.0 tests',flush=True)
main()
