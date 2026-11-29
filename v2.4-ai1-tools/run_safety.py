#!/usr/bin/env python3
"""Focused AI1 safety only. Holds the GPU lock itself; never wrap in flock."""
import argparse,fcntl,hashlib,json,os,subprocess,time,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DATA=Path('/home/cxt/SB/zjl_uav/sgbm-benchmark-v2.0/next-20261123/data-hover35')
GOLD=Path('/home/cxt/SB/zjl_uav/sgbm-benchmark-v2.3-integrated/experiment-build/v2.3-results/correctness/depth-golden-scalar')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def hashes(d):return {p.name:sha(p) for p in sorted(d.iterdir()) if p.is_file()}
def main():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--build',type=Path,default=ROOT/'AI1_V24/build-release')
 ap.add_argument('--out',type=Path,required=True)
 ap.add_argument('--devices',nargs='+',default=['RTX','Intel'],choices=['RTX','Intel'])
 ap.add_argument('--phase',choices=['gpu','cpu'],default='gpu')
 args=ap.parse_args();args.build=args.build.resolve();args.out.mkdir(parents=True,exist_ok=False)
 results=[]
 def run(name,cmd,env=None,expected=0,timeout=120):
  folder=args.out/name;folder.mkdir()
  print('[START]',name,flush=True);start=time.monotonic()
  with (folder/'stdout.log').open('w') as out,(folder/'stderr.log').open('w') as err:
   p=subprocess.Popen(list(map(str,cmd)),stdout=out,stderr=err,env=env)
   deadline=start+timeout
   while p.poll() is None:
    try:p.wait(timeout=min(10,max(.01,deadline-time.monotonic())))
    except subprocess.TimeoutExpired:
     print('[RUNNING]',name,round(time.monotonic()-start,1),flush=True)
     if time.monotonic()>=deadline:
      p.kill();p.wait();break
  record=dict(name=name,command=list(map(str,cmd)),rc=p.returncode,expected=expected,passed=p.returncode==expected,wall_s=time.monotonic()-start,
   env={k:v for k,v in (env or {}).items() if k.startswith(('SGBM_','V24_','AI1_','ASAN_','UBSAN_'))})
  if Path(cmd[0]).is_file():record['executable_sha256']=sha(Path(cmd[0]))
  (folder/'metadata.json').write_text(json.dumps(record,indent=2));results.append(record)
  (args.out/'results.json').write_text(json.dumps(results,indent=2))
  print('[PASS]' if record['passed'] else '[FAIL]',name,'rc=',p.returncode,flush=True)
  if not record['passed']:
   if (args.out/'golden-before.json').exists():
    before=json.loads((args.out/'golden-before.json').read_text());after=hashes(GOLD)
    (args.out/'golden-integrity-on-failure.json').write_text(json.dumps(dict(before=before,after=after,unchanged=before==after),indent=2))
   raise RuntimeError('failed '+name)
  return folder
 base={k:v for k,v in os.environ.items() if not k.startswith(('SGBM_','V24_','AI1_'))}
 if args.phase=='cpu':
  for opt in [0,1]:
   run('ctest-opt'+str(opt),['/usr/bin/ctest','--test-dir',args.build,'--output-on-failure'],{**base,'V24_SPECKLE_OPT':str(opt)},timeout=240)
  return
 with open('/tmp/sgbm-local-benchmark.lock','a+') as lock:
  print('[LOCK] waiting /tmp/sgbm-local-benchmark.lock',flush=True)
  fcntl.flock(lock,fcntl.LOCK_EX)
  probe=run('devices',['/usr/bin/clinfo','-l'],base,timeout=20)
  text=(probe/'stdout.log').read_text()
  if 'Device #' not in text:raise RuntimeError('No GPU: stopping, no fallback')
  # Pin identity to the pre-existing independent manifest before any adapter run.
  trusted=json.loads((ROOT/'v2.4-tools/results/cpu-verification/golden-integrity.json').read_text())['before']
  before=hashes(GOLD)
  if len(before)!=140 or before!=trusted:raise RuntimeError('existing golden identity mismatch/missing; refusing to generate')
  (args.out/'golden-before.json').write_text(json.dumps(before,indent=2))
  for dev in args.devices:
   if (dev=='RTX' and 'RTX' not in text) or (dev=='Intel' and 'Intel' not in text):raise RuntimeError('requested device absent')
   # Exactly the existing J8 flags. No algorithm variants or performance suite.
   import sys
   sys.path.insert(0,str(ROOT/'v2.3-tools'));import v23_common as old
   env={**base,**{k:str(v) for k,v in old.ENV_J4_FUSE1.items()},'SGBM_OMIT_BT_SCRATCH':'1',
    'SGBM_CL_DEVICE':dev,'SGBM_STREAM_TILE':'32','SGBM_STREAM_RING':'1','SGBM_CL_WG':'16','SGBM_CL_LAYOUT':'4',
    'SGBM_PROFILE':'1','OPENBLAS_NUM_THREADS':'1','V24_CPU_GPU_OVERLAP':'1','V24_SPECKLE_OPT':'1'}
   for case in ['upload2','read2','read2-wide','flush','wait','fast-wait','nonstream-wait2','host-wait2','nonstream-paths-wide','host-paths-wide','feature-read2','feature-wait','debug-features-read2','debug-wta-wait','profile','shape-cache','fatal-drain']:
    chosen={**env,'SGBM_PROFILE':'0' if case=='fast-wait' else '1'}
    run(dev+'-'+case,[args.build/'ai1_gpu_safety',case],chosen,expected=86 if case=='fatal-drain' else 0)
   for case in ['left','right','worker','lifecycle']:
    run(dev+'-adapter-'+case,[args.build/'ai1_adapter_safety',case,DATA],env)
   # Focused unchanged-output checks, no warmup/performance claims or matrix.
   for variant,(opt,overlap) in enumerate([(0,0),(1,0),(0,1),(1,1)]):
    chosen={**env,'V24_SPECKLE_OPT':str(opt),'V24_CPU_GPU_OVERLAP':str(overlap),'SGBM_PROFILE':'0','SGBM_Q4_DIR':str(GOLD)}
    run(dev+'-P'+str(variant)+'-golden35',[args.build/'custom_benchmark',DATA,'4','1','0','35','128','gpu_stream','3','0'],chosen)
  after=hashes(GOLD)
  (args.out/'golden-integrity.json').write_text(json.dumps(dict(before=before,after=after,unchanged=before==after),indent=2))
  if before!=after:raise RuntimeError('golden changed')
  (args.out/'scope.json').write_text(json.dumps(dict(full_acceptance=False,actual_gpu_overlap_ms=None,scope='AI1 focused safety; not GPU_ACCEPTANCE'),indent=2))
 with (args.out/'results.csv').open('w') as f:
  writer=csv.DictWriter(f,fieldnames=['name','rc','expected','passed','wall_s']);writer.writeheader()
  writer.writerows({k:r[k] for k in writer.fieldnames} for r in results)
if __name__=='__main__':main()
