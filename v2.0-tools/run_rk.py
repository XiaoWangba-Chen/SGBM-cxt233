#!/usr/bin/env python3
import csv,glob,hashlib,json,math,os,re,subprocess,time
from pathlib import Path
R=Path('/home/hzhy/sgbm-benchmark/rk3576-v2.0'); O=R/'results'; B=R/'build/gpu/custom_benchmark'; DATA=Path('/home/hzhy/sgbm-benchmark/next-20261123/data-hover35')
def read(p):
 try:return Path(p).read_text().strip()
 except OSError:return None
def sample(pid):
 paths=['/proc/meminfo','/proc/stat',f'/proc/{pid}/stat',f'/proc/{pid}/status',f'/proc/{pid}/smaps_rollup']
 paths+=glob.glob('/sys/class/thermal/thermal_zone*/temp')+glob.glob('/sys/devices/system/cpu/cpufreq/policy*/scaling_cur_freq')
 return {p:read(p) for p in paths}
def stats(a):
 a=sorted(a)
 def q(x):
  f=(len(a)-1)*x;l=int(f);h=min(l+1,len(a)-1);return a[l]+(a[h]-a[l])*(f-l)
 return dict(mean=sum(a)/len(a),median=q(.5),p95=q(.95),p99=q(.99),min=a[0],max=a[-1])
def run(label,backend='opencv',threads=4,affinity=None,frames=30,warmup=5,tile=64,wg=32,mode=0,q4=None,fps=0,ring=False,binary=None):
 cached=O/(label+'.json')
 if cached.exists():
  old=json.loads(cached.read_text())
  if old.get('exit_code')==0 and old.get('frames_completed',0)>0 and 'metrics' in old:return old
 env={**os.environ,'SGBM_CL_DEVICE':'Mali','SGBM_PROFILE':'1','SGBM_BUILD_INFO':'1','SGBM_DISPATCH_TRACE':'1','SGBM_STREAM_TILE':str(tile),'SGBM_SGM_WG':str(wg),'SGBM_CL_WG':str(wg),'SGBM_CL_LAYOUT':'4','SGBM_STREAM_RING':str(int(ring)),'OPENBLAS_NUM_THREADS':'1','SGBM_FIXED_FPS':str(fps)}
 if q4:env['SGBM_Q4_DIR']=str(q4)
 benchmark=Path(binary) if binary else B
 cmd=[str(benchmark),str(DATA),str(threads),'1',str(warmup),str(frames),'128',backend,'3',str(mode)]
 if affinity:cmd=['taskset','-c',affinity]+cmd
 started=time.time();t=time.monotonic();tele=[]
 with (O/(label+'.csv')).open('w') as out,(O/(label+'.log')).open('w') as err:
  p=subprocess.Popen(cmd,env=env,stdout=out,stderr=err)
  while p.poll() is None:
   tele.append(dict(seconds=time.monotonic()-t,values=sample(p.pid)))
   time.sleep(.5)
 elapsed=time.monotonic()-t
 (O/(label+'.telemetry.json')).write_text(json.dumps(tele))
 lines=(O/(label+'.csv')).read_text().splitlines();header=next(i for i,x in enumerate(lines) if x.startswith('frame,processing_ms,'));rows=list(csv.DictReader([lines[header]]+[x for x in lines[header+1:] if x.split(',')[0].isdigit() and len(x.split(','))==len(lines[header].split(','))]))
 if not rows or (not fps and len(rows)!=frames):raise RuntimeError(f'{label}: expected {frames} rows, parsed {len(rows)}')
 meta=dict(label=label,backend=backend,threads=threads,affinity=affinity,frames_requested=frames,frames_completed=len(rows),warmup=warmup,tile=tile,wg=wg,mode=mode,ring=ring,fps=fps,command=cmd,exit_code=p.returncode,wall_s=elapsed,start_epoch=started,end_epoch=time.time(),binary=str(benchmark),binary_sha256=hashlib.sha256(benchmark.read_bytes()).hexdigest())
 if rows:
  meta['metrics']={k:stats([float(x[k]) for x in rows]) for k in rows[0] if k!='frame'}
  meta['deadline_misses']=sum(float(x['processing_ms'])>1000/fps for x in rows) if fps else None
  feed=re.search(r'fixed_fps_summary .*wall_s=([0-9.e+-]+) completed_fps=([0-9.e+-]+)',(O/(label+'.log')).read_text())
  meta['feed_wall_s']=float(feed[1]) if feed else None
  meta['completed_fps']=len(rows)/float(feed[1]) if fps and feed else (len(rows)/(frames/fps) if fps else 1000/meta['metrics']['submit_wait_ms']['mean'])
  meta['input_window_nominal_s']=frames/fps if fps else None
  meta['dropped']=frames-len(rows) if fps else 0
 (O/(label+'.json')).write_text(json.dumps(meta,indent=2))
 print(label,'exit',p.returncode,'frames',len(rows),'mean',meta.get('metrics',{}).get('processing_ms',{}).get('mean'),flush=True)
 if p.returncode:raise RuntimeError(label+' failed; see log')
 return meta

def main():
 while not (O/'sgm-correctness-t64-wg32.retry.exit').exists():time.sleep(5)
 if read(O/'sgm-correctness-t64-wg32.retry.exit')!='0':raise RuntimeError('SGM correctness failed')
 # CPU affinity mapping confirmed from CPU parts and policies. No clocks changed.
 cpu=[]
 for affinity,ts in [(None,[1,2,4,8]),('4-7',[1,2,4]),('0-3',[4])]:
  for threads in ts:cpu.append(run('cpu-screen-ocv-'+str(affinity)+'-t'+str(threads),threads=threads,affinity=affinity))
 for backend in ['scalar','neon']:
  for mode in ([0] if backend=='scalar' else [0,1,2]):cpu.append(run('cpu-screen-'+backend+'-m'+str(mode),backend=backend,threads=1,affinity='4-7',mode=mode,frames=30 if backend=='neon' else 10))
 # CPU baseline must not use the GPU-only serial shared-matcher build.
 cpuvalid=[]
 for build,definitions in [('cpu-base',''),('cpu-combined','SGM_NEON_BT16=1;SGM_OPT_CACHE_MIN=1;SGM_OPT_FUSE=1')]:
  binary=R/'build'/build/'custom_benchmark'
  if not binary.exists():
   with (O/(build+'-build.log')).open('w') as log:
    subprocess.run(['cmake','-S',str(R/'v1.5/source'),'-B',str(R/'build'/build),'-DCMAKE_BUILD_TYPE=Release','-DCMAKE_PREFIX_PATH=/home/hzhy/sgbm-benchmark/sdk-install','-DOpenCL_INCLUDE_DIR='+str(R/'include'),'-DOpenCL_LIBRARY='+str(R/'lib/libOpenCL.so'),'-DSGBM_V14_SHARE_WORKSPACE=OFF','-DSGM_EXPERIMENT='+definitions,'-DCMAKE_EXPORT_COMPILE_COMMANDS=ON'],stdout=log,stderr=log,check=True)
    subprocess.run(['cmake','--build',str(R/'build'/build),'-j2','--target','custom_benchmark','custom_sgbm_test','custom_sgbm_neon_test'],stdout=log,stderr=log,check=True)
    subprocess.run(['ctest','--test-dir',str(R/'build'/build),'--output-on-failure'],stdout=log,stderr=log,check=True)
  if build=='cpu-base':cpuvalid.append(run('cpu-valid-scalar',backend='scalar',threads=1,affinity='4-7',frames=10,binary=binary))
  for mode in [0,1,2]:cpuvalid.append(run(f'cpu-valid-neon-{build}-m{mode}',backend='neon',threads=1,affinity='4-7',mode=mode,binary=binary))
 cpu+=cpuvalid
 (O/'cpu-valid-summary.json').write_text(json.dumps(cpuvalid,indent=2))
 neon=min([x for x in cpuvalid if x['backend']=='neon'],key=lambda x:x['metrics']['processing_ms']['mean'])
 (O/'cpu-screen-summary.json').write_text(json.dumps(cpu,indent=2))
 q=O/'q4-golden';q.mkdir(exist_ok=True)
 run('q4-scalar',backend='scalar',threads=1,affinity='4-7',frames=35,warmup=0,q4=q)
 run('q4-neon',backend='neon',threads=1,affinity='4-7',frames=35,warmup=0,q4=q)
 run('q4-neon-best-cpu',backend='neon',threads=1,affinity='4-7',frames=35,warmup=0,q4=q,mode=neon['mode'],binary=neon['binary'])
 gpu=[]
 for tile in [32,64,128]:
  for wg in [16,32,64,128]:gpu.append(run(f'gpu-screen-t{tile}-wg{wg}',backend='gpu_stream',threads=4,affinity='4-7',tile=tile,wg=wg))
 for tile in [16,256,608]:
  wg=min(gpu,key=lambda x:x['metrics']['processing_ms']['mean'])['wg'];gpu.append(run(f'gpu-screen-t{tile}-wg{wg}',backend='gpu_stream',threads=4,affinity='4-7',tile=tile,wg=wg))
 (O/'gpu-screen-summary.json').write_text(json.dumps(gpu,indent=2))
 speed=min(gpu,key=lambda x:x['metrics']['processing_ms']['mean']);memory=min(gpu,key=lambda x:max(x['metrics']['left_device_bytes']['mean'],x['metrics']['right_device_bytes']['mean']));cpuBest=min(gpu,key=lambda x:x['metrics']['cpu_ms']['mean']);balance=min([x for x in gpu if max(x['metrics']['left_device_bytes']['mean'],x['metrics']['right_device_bytes']['mean'])<100*1024**2],key=lambda x:x['metrics']['processing_ms']['mean'])
 chosen={'speed':speed,'memory':memory,'cpu':cpuBest,'balance':balance};(O/'chosen.json').write_text(json.dumps(chosen,indent=2))
 for tile,wg in sorted({(x['tile'],x['wg']) for x in chosen.values()}):run(f'q4-gpu-t{tile}-wg{wg}',backend='gpu_stream',threads=4,affinity='4-7',tile=tile,wg=wg,frames=35,warmup=0,q4=q)
 run('ring-on-short',backend='gpu_stream',tile=balance['tile'],wg=balance['wg'],affinity='4-7',ring=True)
 ocv=min([x for x in cpu if x['backend']=='opencv' and x['threads']>1],key=lambda x:x['metrics']['processing_ms']['mean']);neon=min([x for x in cpuvalid if x['backend']=='neon'],key=lambda x:x['metrics']['processing_ms']['mean'])
 configs=[('opencv-t1',dict(backend='opencv',threads=1,affinity=next(x['affinity'] for x in cpu if x['backend']=='opencv' and x['threads']==1))),('opencv-best',dict(backend='opencv',threads=ocv['threads'],affinity=ocv['affinity'])),('scalar',dict(backend='scalar',threads=1,affinity='4-7',binary=R/'build/cpu-base/custom_benchmark')),('neon-best',dict(backend='neon',threads=1,mode=neon['mode'],affinity='4-7',binary=neon['binary']))]
 for name in ['speed','memory','balance']:
  x=chosen[name];configs.append(('gpu-'+name,dict(backend='gpu_stream',threads=4,affinity='4-7',tile=x['tile'],wg=x['wg'])))
 formal=[]
 for name,kw in configs:formal.append(run('formal-'+name,**kw,frames=70 if name=='scalar' else 525,warmup=5 if name=='scalar' else 50))
 (O/'formal-summary.json').write_text(json.dumps(formal,indent=2))
 # Required fixed-rate overload trials as well as attainable-rate comparison.
 major=[configs[1],configs[3],configs[-1]]
 for name,kw in major:
  for fps in [5,10,15]:run(f'fixed{fps}-'+name,**kw,frames=60*fps,warmup=0,fps=fps)
 # Equal attained-rate resource comparison below all measured saturation rates.
 equalFps=min(5,0.8*min(x['completed_fps'] for x in formal if x['label'] in ['formal-opencv-best','formal-neon-best','formal-gpu-balance']))
 for name,kw in major:run('equal-fps-'+name,**kw,frames=max(1,math.ceil(60*equalFps)),warmup=0,fps=equalFps)
 # Duration based on measured mean, all runs >= 5/30 minutes, bounded replay.
 for seconds in [300,1800]:
  for name,kw in [configs[1],configs[-1]]:
   measured=next(x for x in formal if x['label']=='formal-'+name)
   label=f'stability{seconds}-'+name
   count=max(1,math.ceil(seconds*measured['completed_fps']*1.10))
   for attempt in range(5):
    result=run(label,**kw,frames=count,warmup=0)
    if result['wall_s']>=seconds and result['metrics']['submit_wait_ms']['mean']*result['frames_completed']/1000>=seconds:break
    archive=O/'short-duration-stability';archive.mkdir(exist_ok=True)
    count=math.ceil(result['frames_requested']*seconds/result['wall_s']*1.15)
    for suffix in ['.json','.csv','.log','.telemetry.json']:
     (O/(label+suffix)).rename(archive/(label+f'.attempt{attempt}'+suffix))
   else:raise RuntimeError(label+' did not reach required continuous duration')
 (O/'SUITE_COMPLETE').write_text('complete\n')
if __name__=='__main__':main()
