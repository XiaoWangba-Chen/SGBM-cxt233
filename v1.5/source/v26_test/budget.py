import time,json,subprocess,os,signal
from pathlib import Path
home=Path(__file__).resolve().parent
ledger=home/'seconds.jsonl'
def remaining():
 return 119-sum(json.loads(x)['seconds'] for x in ledger.read_text().splitlines()) if ledger.exists() else 119
def timed(key,cmd,env,log,limit=18):
 timeout=min(limit,remaining())
 if timeout<1: raise RuntimeError("budget exhausted")
 start=time.monotonic()
 with log.open('xb') as err:
  p=subprocess.Popen(cmd,env=env,stdout=subprocess.PIPE,stderr=err,start_new_session=True,cwd=home)
  try:b=p.communicate(timeout=timeout)[0]
  except subprocess.TimeoutExpired:
   os.killpg(p.pid,signal.SIGKILL);b=p.communicate()[0]
 with ledger.open('a') as f:
  print(json.dumps(dict(key=key,cmd=cmd,env=env,rc=p.returncode,seconds=time.monotonic()-start,bytes=len(b))),file=f)
 return subprocess.CompletedProcess(cmd,p.returncode,b)
if __name__=='__main__':
 import resource
 resource.setrlimit(resource.RLIMIT_CORE,(0,0))
 R=home.parent/'rk3576-short-20261215'
 env=dict(PATH=os.environ['PATH'],HOME=os.environ['HOME'],OPENBLAS_NUM_THREADS='1',SGBM_CL_DEVICE='NVIDIA',ACE_UNAV_TRACE='summary')
 env.update(x.split('=') for x in (R/'j8.env').read_text().split())
 tests=home/'final-tests';tests.mkdir()
 def test(name,args,opts={},reject=False):
  log=tests/(name+'.log')
  r=timed(name,args,env|opts,log,30)
  (tests/(name+'.out')).write_bytes(r.stdout)
  print(name,r.returncode,flush=True)
  if reject:assert r.returncode>0 and 'requires' in log.read_text()
  else:r.check_returncode()
 test('ctest',['ctest','--test-dir','build','-V'])
 test('wta',['build/wta_correctness'])
 test('fastwait',['build/ai1_gpu_safety','fast-wait'],dict(SGBM_UD_WTA_V2='1'))
 for t in ('left','worker','right','rightpost'):
  test(t,['build/ai1_adapter_safety',t,str(R/'screen')],dict(SGBM_PAIR_COST_REUSE='1',SGBM_PAIR_PATCH_V2='1',SGBM_PAIR_PARALLEL_POST='1',SGBM_UD_WTA_V2='1'))
 for flag in ['SGBM_PAIR_PATCH_V2','SGBM_PAIR_PARALLEL_POST','SGBM_PAIR_COST_REUSE','SGBM_UD_WTA_V2']:
  test(flag,['build/custom_benchmark',str(R/'screen'),'4','1','0','1','128','gpu_stream','3','0'],{flag:'1','SGBM_SGM_FUSE_WTA':'0'},True)
