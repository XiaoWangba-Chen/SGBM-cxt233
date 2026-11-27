#!/usr/bin/env python3
"""Sequential measurements. Repeated replay increases samples, not independent scenes."""
import csv,hashlib,json,os,re,subprocess,sys,threading,time,glob
from pathlib import Path
R=Path(__file__).resolve().parent; ROOT=R.parent; O=R/'results'; B=Path(os.environ.get('SGBM_BENCH_BINARY',str(R/'build-v16/custom_benchmark'))); DATA=Path(os.environ.get('SGBM_DATA_DIR',str(ROOT/'next-20261123/data-hover35')))
def pct(a,q):
 a=sorted(a);x=(len(a)-1)*q;i=int(x);j=min(i+1,len(a)-1);return a[i]+(a[j]-a[i])*(x-i)
def stats(a):return dict(mean=sum(a)/len(a),median=pct(a,.5),p95=pct(a,.95),p99=pct(a,.99),min=min(a),max=max(a))
def run(label,backend,threads=4,frames=30,warmup=5,profile=True,tile=64,layout=4,wg=128,prefetch=1,compact=0,q4=None,sgm_wg=128,sgm_tile=0,wta_layout=0,shared_workspace=False,speckle_reuse=False,stream_tile=128):
 env={**os.environ,'ACE_UNAV_TRACE':'summary','SGBM_CL_DEVICE':os.environ.get('SGBM_CL_DEVICE','NVIDIA'),'SGBM_CL_TILE':str(tile),'SGBM_CL_LAYOUT':str(layout),'SGBM_CL_WG':str(wg),'SGBM_CL_PREFETCH':str(prefetch),'SGBM_CL_COMPACT':str(compact)}
 env.update(SGBM_SGM_WG=str(sgm_wg),SGBM_SGM_TILE=str(sgm_tile),SGBM_WTA_LAYOUT=str(wta_layout))
 env['SGBM_SPECKLE_REUSE']='1' if speckle_reuse else '0'
 env['SGBM_STREAM_TILE']=str(stream_tile)
 if profile:env['SGBM_PROFILE']='1'
 else:env.pop('SGBM_PROFILE',None)
 if q4:env['SGBM_Q4_DIR']=str(q4)
 cmd=['taskset','-c','0-11',str(B),str(DATA),str(threads),'1',str(warmup),str(frames),'128',backend,'3','0']
 telemetry=[];done=threading.Event();proc=None
 def monitor():
  while not done.is_set():
   t=time.monotonic()
   try:
    q=subprocess.run(['nvidia-smi','--query-gpu=timestamp,utilization.gpu,memory.used,temperature.gpu,power.draw,clocks.gr,clocks.sm','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)
    app=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)
    rss=None
    if proc is not None:
     try:rss=next((int(x.split()[1]) for x in Path(f'/proc/{proc.pid}/status').read_text().splitlines() if x.startswith('VmRSS:')),None)
     except Exception:pass
    telemetry.append(dict(seconds=t-t0,gpu=q.stdout.strip(),compute=app.stdout.strip(),process_rss_kib=rss,sensors={f:Path(f).read_text().strip() for pat in ['/sys/devices/system/cpu/cpufreq/policy*/scaling_cur_freq','/sys/class/thermal/thermal_zone*/temp'] for f in glob.glob(pat)}))
   except Exception as e:telemetry.append(dict(error=str(e)))
   done.wait(.5)
 t0=time.monotonic();th=threading.Thread(target=monitor);th.start()
 with (O/(label+'.csv')).open('w') as out,(O/(label+'.log')).open('w') as err:
  p=subprocess.Popen(cmd,stdout=out,stderr=err,env=env);proc=p;proc.wait()
 done.set();th.join();(O/(label+'.telemetry.json')).write_text(json.dumps(telemetry,indent=2))
 if p.returncode:raise RuntimeError(f'{label} failed {p.returncode}: '+(O/(label+'.log')).read_text()[-2000:])
 rows=[r for r in csv.DictReader((O/(label+'.csv')).open()) if r['frame'].isdigit()]
 fixed_fps=float(os.environ.get('SGBM_FIXED_FPS','0') or 0)
 if fixed_fps>0: assert 0<len(rows)<=frames,(label,len(rows),frames)
 else: assert len(rows)==frames,(label,len(rows))
 e=dict(affinity='0-11 (P cores)',label=label,backend=backend,threads=threads,frames=frames,warmup=warmup,unique_pairs=35,profile=profile,tile=tile,layout=layout,wg=wg,prefetch=prefetch,compact=compact,sgm_wg=sgm_wg,sgm_tile=sgm_tile,wta_layout=wta_layout,shared_workspace=shared_workspace,speckle_reuse=speckle_reuse,stream_tile=stream_tile,stream_ring=os.environ.get('SGBM_STREAM_RING','0') not in ('','0'),command=cmd,exit_code=p.returncode,wall_s=time.monotonic()-t0,binary_sha256=hashlib.sha256(B.read_bytes()).hexdigest())
 e['kernel_sha256']={f:hashlib.sha256((R/'source'/f).read_bytes()).hexdigest() for f in ['cost.cl','sgm.cl']}
 for k in rows[0]:
  if k=='frame':continue
  e[k]=stats([float(r[k]) for r in rows])
 e['fixed_fps']=fixed_fps or None
 e['dropped_frames']=frames-len(rows) if fixed_fps>0 else 0
 e['completed_fps']=(len(rows)/(frames/fixed_fps) if fixed_fps>0 else None)
 e['cpu_percent_one_core']=(sum(float(r['cpu_ms']) for r in rows)/(e['wall_s']*1000)*100 if fixed_fps>0 else 100*e['cpu_ms']['mean']/e['submit_wait_ms']['mean'])
 e['rss_mib']=int(re.search(r'peak_rss_kib=(\d+)',(O/(label+'.log')).read_text())[1])/1024
 e['gpu_util_percent']=stats([float(t['gpu'].split(',')[1]) for t in telemetry if 'gpu'in t and len(t['gpu'].split(','))>=5]) if telemetry else None
 e['gpu_process_peak_mib']=max([float(line.split(',')[1].strip()) for t in telemetry for line in t.get('compute','').splitlines() if len(line.split(','))>=2 and line.split(',')[0].strip()==str(p.pid) and line.split(',')[1].strip().replace('.','',1).isdigit()] or [0])
 e['stages']={}
 for k in ['prep_ms','bt_ms','window_ms','aggregate_ms','select_ms','speckle_ms','convert_ms','h2d','feature_gpu','bt_gpu','block_gpu','d2h','wait','enqueue','h2d_bytes','d2h_bytes','reads','waits','path0','path1','path2','wta_gpu','device_bytes','launches','writes','box_h','box_v','bt_rows','horizontal_rows','halo_repeat_rows','device_copy_bytes','device_copies']:
  e['stages'][k]=stats([max(float(r['left_'+k]),float(r['right_'+k])) if k=='device_bytes' and shared_workspace else float(r['left_'+k])+float(r['right_'+k]) for r in rows])
 (O/(label+'.json')).write_text(json.dumps(e,indent=2));print(label,round(e['processing_ms']['mean'],3),round(e['cpu_ms']['mean'],3),flush=True);return e
if __name__=='__main__':
 mode=sys.argv[1]
 choice={'clbt':dict(tile=32,compact=0),'clblock':dict(tile=8,compact=1)}
 if (O/'selected.json').exists():choice.update(json.loads((O/'selected.json').read_text()))
 if mode=='tune':
  for wg in [32,64,128,256]:
   for tile in [0,16,64,128]:run(f'tune-wg{wg}-tile{tile}','clsgm_wta',sgm_wg=wg,sgm_tile=tile)
  for layout in [0,1]:run(f'tune-wta{layout}','clsgm_wta',wta_layout=layout)
 elif mode=='validate':
  q=R/'q4-custom';q.mkdir(exist_ok=True)
  for backend in ['scalar','avx2','clbt','clblock','clsgm','clsgm_wta','gpu_features']:run('q4-'+backend,backend,frames=35,warmup=0,profile=True,q4=q,**choice.get(backend,{}))
 elif mode=='short':
  for backend in ['opencv','scalar','avx2','clbt','clblock','clsgm','clsgm_wta']:
   run(f'short-{backend}',backend,**choice.get(backend,{}))
 elif mode=='long':
  for backend in ['opencv','scalar','avx2','clbt','clblock','clsgm','clsgm_wta']:
   run(f'long-{backend}-t4',backend,frames=525,warmup=50,**choice.get(backend,{}))
 elif mode=='speckle':
  for repeat in range(2):
   run(f'speckle-v15-ab{repeat}','gpu_stream',frames=35,warmup=5,profile=True,speckle_reuse=False)
   run(f'speckle-v16-reuse{repeat}','gpu_stream',frames=35,warmup=5,profile=True,speckle_reuse=True)
 elif mode=='sgm':
  for repeat in range(2):
   for tile,wg in [(64,128),(128,128),(256,32),(256,64),(256,128),(608,32),(608,64),(608,128)]:
    run(f'sgm-t{tile}-wg{wg}-ab{repeat}','gpu_stream',frames=35,warmup=5,profile=True,sgm_wg=wg,sgm_tile=0,stream_tile=tile)
 elif mode=='long':
  run('long-opencv','opencv',frames=525,warmup=50,profile=True)
  run('long-avx2','avx2',frames=525,warmup=50,profile=True)
  for tile,wg in [(128,128),(64,128),(256,64),(608,64)]:
   run(f'long-t{tile}-wg{wg}','gpu_stream',frames=525,warmup=50,profile=True,sgm_wg=wg,stream_tile=tile)
 else:raise SystemExit('mode: tune/validate/short/long/speckle/sgm')
