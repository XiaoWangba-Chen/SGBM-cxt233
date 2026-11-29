#!/usr/bin/env python3
"""Local-only V2.4 correctness gate and controlled P0/P1/P2/P3 suites.
No SSH, no target-board launch, no CPU fallback. Run from any directory.
"""
import argparse,csv,fcntl,hashlib,json,os,signal,subprocess,sys,threading,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'v2.3-tools'))
import v23_common as old
BUILD=ROOT/'experiment-build/host-v24'; OUT=ROOT/'experiment-build/v2.4-results'
DATA=old.DATA_DIR; LOCK=Path('/tmp/sgbm-local-benchmark.lock')
J8={**old.ENV_J4_FUSE1,'SGBM_OMIT_BT_SCRATCH':1}
VARIANTS={'P0':(0,0),'P1':(1,0),'P2':(0,1),'P3':(1,1)}
RESUME_VERIFY=False
# The existing matrix is useful evidence, but does not cover the entire requested
# GPU exception/lifecycle acceptance. Never certify those cases from CPU tests.
PENDING_GPU_ACCEPTANCE=[
 'gpu_fault_injection_and_transfer_drain',
 'worker_fault_injection_with_gpu_adapter',
 'overlap_adapter_resolution_and_lifecycle_changes',
 'original_v23_binary_crosscheck',
]
def require_full_gpu_acceptance(accepted,binary_hash,devices):
 if accepted.get('binary_sha256')!=binary_hash or not set(devices)<=set(accepted.get('devices',[])):
  raise RuntimeError('Stale binary/device correctness gate')
 if accepted.get('full_acceptance') is not True or not all(accepted.get('coverage',{}).get(k) is True for k in PENDING_GPU_ACCEPTANCE):
  raise RuntimeError('Full GPU exception/lifecycle acceptance incomplete; matrix-only verification cannot authorize performance acceptance')

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def clean():return {k:v for k,v in os.environ.items() if not k.startswith(('SGBM_','AI1_','V24_'))}
def environment(device,variant,profile=0,tile=32):
 opt,overlap=VARIANTS[variant]
 return {**clean(),**{k:str(v) for k,v in J8.items()},'SGBM_CL_DEVICE':device,'SGBM_STREAM_TILE':str(tile),'SGBM_STREAM_RING':'1','SGBM_CL_WG':'16','SGBM_CL_LAYOUT':'4','SGBM_CONFIG_TRACE':'1','SGBM_PROFILE':str(profile),'V24_SPECKLE_OPT':str(opt),'V24_CPU_GPU_OVERLAP':str(overlap),'OPENBLAS_NUM_THREADS':'1'}
def _resume_match(folder,command,env_subset,affinity,binary_hash,executable_hash,executable):
 meta_path=folder/'metadata.json'
 if not meta_path.exists():return False,'no completed metadata'
 try:previous=json.loads(meta_path.read_text())
 except (OSError,ValueError):return False,'unreadable metadata'
 expected={'command':command,'env':env_subset,'affinity':affinity,'binary_sha256':binary_hash}
 if previous.get('exit_code')!=0 or previous.get('status') in ('interrupted','timeout','running','failed'):
  return False,'not a successful completed run'
 if any(previous.get(key)!=value for key,value in expected.items()):return False,'command/configuration/binary changed'
 if not all((folder/name).exists() for name in ['stdout.csv','stderr.log','process.time']):return False,'incomplete output files'
 if previous.get('executable_sha256'):
  return previous['executable_sha256']==executable_hash,'executable SHA256'
 # Compatibility with the two successful runs made before executable hashing.
 # Require all original source fingerprints and unchanged executable mtime;
 # do not upgrade these legacy records to a full GPU acceptance certificate.
 manifest=ROOT/'v2.4-tools/results/cpu-verification/verification-manifest.json'
 try:
  sources=json.loads(manifest.read_text())['source_sha256']
  legacy_ok=all((ROOT/key).is_file() and sha(ROOT/key)==value for key,value in sources.items())
  legacy_ok=legacy_ok and Path(executable).stat().st_mtime_ns<=meta_path.stat().st_mtime_ns
 except (OSError,ValueError,KeyError):legacy_ok=False
 return legacy_ok,'legacy: matching benchmark SHA256, source fingerprints and pre-existing executable mtime'

def _stop_process_group(proc):
 # Child has its own session. Ctrl-C reaches the runner; explicitly drain/kill
 # the whole time/taskset/test group, rather than only the time wrapper.
 try:os.killpg(proc.pid,signal.SIGTERM)
 except ProcessLookupError:pass
 deadline=time.monotonic()+5
 while time.monotonic()<deadline:
  proc.poll()
  try:os.killpg(proc.pid,0)
  except ProcessLookupError:break
  time.sleep(.1)
 else:
  try:os.killpg(proc.pid,signal.SIGKILL)
  except ProcessLookupError:pass
 proc.wait(timeout=5)

def _progress_tail(folder):
 for name in ['stdout.csv','stderr.log']:
  try:
   with (folder/name).open('rb') as f:
    f.seek(0,2);f.seek(max(0,f.tell()-4096));lines=f.read().decode(errors='replace').splitlines()
   if lines:return lines[-1][-160:]
  except OSError:pass
 return 'no output yet; see logs'

def execute(name,cmd,env,affinity,timeout=7200):
 folder=OUT/'runs'/name
 executable=cmd[0];executable_hash=sha(Path(executable));binary_hash=sha(BUILD/'custom_benchmark')
 if affinity:cmd=['taskset','-c',affinity,*cmd]
 env_subset={k:v for k,v in env.items() if k.startswith(('SGBM_','AI1_','V24_'))}
 print(f'[LOCK] {name}: waiting for {LOCK}',flush=True)
 with LOCK.open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  foreign=old.check_foreign_gpu_procs()
  if foreign:raise RuntimeError(f'Competing benchmark processes: {foreign}')
  if folder.exists():
   if not RESUME_VERIFY:raise RuntimeError(f'Refusing to overwrite existing run: {folder}. For correctness only, use --resume.')
   matches,reason=_resume_match(folder,cmd,env_subset,affinity,binary_hash,executable_hash,executable)
   if matches:
    print(f'[SKIP PASS] {name}: {reason}',flush=True)
    return folder
   archive_root=OUT/'runs-interrupted';archive_root.mkdir(parents=True,exist_ok=True)
   archive=archive_root/f'{name}-{time.strftime("%Y%m%d-%H%M%S")}-{time.time_ns()}'
   folder.rename(archive)
   (archive/'resume-archive.json').write_text(json.dumps({'reason':reason,'original_path':str(folder),'archived_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())},indent=2))
   print(f'[PRESERVED] {name}: {reason}; previous attempt -> {archive}',flush=True)
  folder.mkdir(parents=True)
  print(f'[START] {name}; logs: {folder}',flush=True)
  (folder/'processes.txt').write_text(subprocess.check_output(['ps','-eo','pid,comm,pcpu,args','--sort=-pcpu'],text=True))
  samples=[];stop=threading.Event();start=time.monotonic()
  meta={'command':cmd,'env':env_subset,'affinity':affinity,'exit_code':None,'status':'running','binary_sha256':binary_hash,'executable_sha256':executable_hash,'gpu_timing_note':'host_overlap_ms intersects CPU Speckle with right matcher host interval; NOT actual GPU event overlap'}
  (folder/'metadata.json').write_text(json.dumps(meta,indent=2))
  error=None
  with (folder/'stdout.csv').open('w') as stdout,(folder/'stderr.log').open('w') as stderr:
   proc=subprocess.Popen(['/usr/bin/time','-v','-o',str(folder/'process.time'),*cmd],stdout=stdout,stderr=stderr,env=env,start_new_session=True)
   meta.update(pid=proc.pid,process_group=proc.pid)
   (folder/'metadata.json').write_text(json.dumps(meta,indent=2))
   def monitor():
    while not stop.is_set():
     rec={'t_s':time.monotonic()-start,'host':old.sample_host_telemetry()}
     try:
      ids=Path(f'/proc/{proc.pid}/task/{proc.pid}/children').read_text().split()
      if ids:
       pid=ids[0];rec['pid']=int(pid)
       rec['smaps_rollup']=Path(f'/proc/{pid}/smaps_rollup').read_text()
       rec['status']=Path(f'/proc/{pid}/status').read_text()
       if not (folder/'sample.smaps').exists() and rec['t_s']>1:
        (folder/'sample.smaps').write_text(Path(f'/proc/{pid}/smaps').read_text())
     except OSError as e:rec['proc_sample_error']=str(e)
     samples.append(rec);stop.wait(.5)
   sampler=threading.Thread(target=monitor);sampler.start()
   try:
    deadline=start+timeout;heartbeat=start+10
    while proc.poll() is None:
     now=time.monotonic()
     if now>=deadline:raise subprocess.TimeoutExpired(cmd,timeout)
     try:proc.wait(timeout=min(1,max(.01,deadline-now)))
     except subprocess.TimeoutExpired:pass
     if proc.poll() is None and time.monotonic()>=heartbeat:
      print(f'[RUNNING {time.monotonic()-start:.0f}s] {name}: {_progress_tail(folder)}',flush=True)
      heartbeat=time.monotonic()+10
    rc=proc.returncode
   except BaseException as exc:
    error=exc
    try:_stop_process_group(proc)
    finally:rc=proc.returncode
   finally:
    stop.set();sampler.join()
  (folder/'telemetry.json').write_text(json.dumps(samples,indent=2))
  status='interrupted' if isinstance(error,KeyboardInterrupt) else 'timeout' if isinstance(error,subprocess.TimeoutExpired) else 'failed' if error or rc else 'passed'
  meta.update(exit_code=rc,status=status,wall_s=time.monotonic()-start)
  if error:meta['error_type']=type(error).__name__
  (folder/'metadata.json').write_text(json.dumps(meta,indent=2))
  print(f'[{status.upper()} {meta["wall_s"]:.2f}s] {name}; rc={rc}',flush=True)
  if error:raise error
  if rc:raise RuntimeError(f'{name}: exit {rc}; see {folder}/stderr.log')
 return folder
def benchmark_cmd(warmup,frames):return [str(BUILD/'custom_benchmark'),str(DATA),'4','1',str(warmup),str(frames),'128','gpu_stream','3','0']
def parse_frames(folder):
 lines=(folder/'stdout.csv').read_text().splitlines();i=next(i for i,l in enumerate(lines) if l.startswith('frame,processing_ms,'));n=len(lines[i].split(','))
 rows=list(csv.DictReader([lines[i]]+[l for l in lines[i+1:] if l.split(',')[0].isdigit() and len(l.split(','))==n]));return rows
def summarize(folder,expected=None):
 rows=parse_frames(folder)
 if expected is not None and len(rows)!=expected:raise RuntimeError(f'Frame count {len(rows)} != {expected}')
 # Never sum shared GPU workspace; never add independent percentile values.
 report={'frames':len(rows),'statistics':{k:old.stat_dict([float(r[k]) for r in rows]) for k in rows[0]},'speckle_pair_ms':old.stat_dict([float(r['left_speckle_ms'])+float(r['right_speckle_ms']) for r in rows]),'device_bytes':max(float(r[k]) for r in rows for k in ['left_device_bytes','right_device_bytes'])}
 if not int(float(rows[0]['left_events_profiled'])):
  fields=['h2d','feature_gpu','bt_gpu','block_gpu','bt_block_fused','d2h','device_copy_ms','path0','path1','path2','wta_gpu','box_h','box_v']
  for side in ['left','right']:
   for key in fields:report['statistics'][side+'_'+key]=None
 report['actual_gpu_overlap_ms']=None
 (folder/'summary.json').write_text(json.dumps(report,indent=2));return report

def main():
 global RESUME_VERIFY
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('phase',choices=['verify','screen','formal','final','tiles','paced']);ap.add_argument('--devices',nargs='+',choices=['RTX','Intel'],default=['RTX','Intel']);ap.add_argument('--affinity',required=True,help='Choose the same available host CPU set for every A/B run');ap.add_argument('--candidates',nargs='+',choices=list(VARIANTS),default=['P1','P2','P3']);ap.add_argument('--resume',action='store_true',help='Correctness only: reuse matching successful runs and preserve/retry interrupted attempts');args=ap.parse_args()
 if args.resume and args.phase!='verify':ap.error('--resume is restricted to verify; performance runs must remain separate')
 RESUME_VERIFY=args.resume
 OUT.mkdir(parents=True,exist_ok=True);stamp=OUT/'GPU_ACCEPTANCE.json';binary_hash=sha(BUILD/'custom_benchmark')
 if args.phase=='verify':
  # Require existing independent full golden. Missing files must never be generated silently.
  gold=OUT/'correctness/depth-golden'
  if len(list(gold.glob('*')))!=140:raise RuntimeError('Require the 140 independent scalar Q4/LR/Depth golden files in '+str(gold))
  before={p.name:sha(p) for p in gold.iterdir()}
  passed=[]
  for dev in args.devices:
   env=environment(dev,'P1',1)
   for target in ['feature_correctness','wta_correctness','opencl_correctness','v23_buffer_switch_test']:
    extra=['--synthetic-only'] if target=='opencl_correctness' else [str(DATA)] if target=='v23_buffer_switch_test' else []
    execute(f'verify-{dev}-{target}',[str(BUILD/target),*extra],env,args.affinity)
   for variant in VARIANTS:
    for profile in [0,1]:
     env=environment(dev,variant,profile)
     # Full GPU intermediate suite, incl. D128 int16/int32, negative minD and tail tiles.
     synthetic={**env,'SGBM_CORRECTNESS_STREAMING':'1','SGBM_STREAM_TILE':'3'}
     execute(f'verify-{dev}-{variant}-prof{profile}-synthetic',[str(BUILD/'sgm_correctness')],synthetic,args.affinity)
     adapter={**env,'SGBM_Q4_DIR':str(gold)}
     execute(f'verify-{dev}-{variant}-prof{profile}-hover70',benchmark_cmd(0,70),adapter,args.affinity)
   execute(f'verify-{dev}-hover35-intermediates',[str(BUILD/'sgm_correctness'),str(DATA)],{**env,'SGBM_CORRECTNESS_STREAMING':'1'},args.affinity)
   passed.append(dev)
  if before!={p.name:sha(p) for p in gold.iterdir()}:raise RuntimeError('Golden integrity changed')
  # Reserve GPU_ACCEPTANCE.json for the full expanded suite, not this matrix.
  matrix=OUT/'GPU_VERIFY_MATRIX.json'
  matrix.write_text(json.dumps({'binary_sha256':binary_hash,'devices':passed,'golden':before,
   'full_acceptance':False,'coverage_scope':'existing GPU matrix only',
   'pending_gpu_acceptance':PENDING_GPU_ACCEPTANCE},indent=2))
  print(f'Existing GPU matrix passed: {matrix}. Full acceptance pending; GPU_ACCEPTANCE.json was NOT generated.',flush=True)
  return
 if not stamp.exists():raise RuntimeError('GPU correctness gate missing; run verify first. CPU tests do not satisfy this gate.')
 accepted=json.loads(stamp.read_text())
 require_full_gpu_acceptance(accepted,binary_hash,args.devices)
 frames,warmup={'screen':(20,5),'formal':(70,5),'final':(525,50),'tiles':(70,5),'paced':(70,5)}[args.phase]
 for dev in args.devices:
  sequence=list(VARIANTS) if args.phase in ['screen','formal'] else [v for candidate in args.candidates for v in ['P0',candidate,candidate,'P0']] if args.phase=='final' else args.candidates
  for i,variant in enumerate(sequence):
   for tile in ([16,32,64] if args.phase=='tiles' else [32]):
    for fps in ([5,10,15,20] if args.phase=='paced' else [0]):
     env=environment(dev,variant,0,tile)
     if fps:env['SGBM_FIXED_FPS']=str(fps)
     name=f'{args.phase}-{dev}-{i}-{variant}-T{tile}-fps{fps}'
     folder=execute(name,benchmark_cmd(warmup,frames),env,args.affinity)
     summary=summarize(folder,None if fps else frames)
     print(name,summary['statistics']['processing_ms'],flush=True)
 # paced preserves historical serial feed semantics, not asynchronous product acceptance.
if __name__=='__main__':
 try:main()
 except KeyboardInterrupt:
  print('Stopped by Ctrl-C. Attempt logs were preserved; resume correctness with --resume.',file=sys.stderr,flush=True)
  raise SystemExit(130)
 except subprocess.TimeoutExpired as exc:
  print(f'TIMEOUT: {exc}. Logs preserved; resume correctness with --resume.',file=sys.stderr,flush=True)
  raise SystemExit(124)
 except RuntimeError as exc:
  print(f'ERROR: {exc}',file=sys.stderr,flush=True)
  raise SystemExit(1)
