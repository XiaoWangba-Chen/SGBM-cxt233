"""Offline, board-local only. No transport or discovery. See BOARD.md."""
from pathlib import Path
import argparse,csv,fcntl,hashlib,io,json,os,re,statistics,subprocess,time
import numpy as np
if not __debug__:raise RuntimeError('assertions required')
ap=argparse.ArgumentParser()
ap.add_argument('phase',choices=['screen','holdout'])
ap.add_argument('--execute-on-board',action='store_true',required=True)
ap.add_argument('--config',type=Path,required=True)
args=ap.parse_args()
cfg=json.loads(args.config.read_text())
phase=args.phase
out=Path(cfg['out']);out.mkdir(exist_ok=True)
lock=(out/'lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
ledger=out/'seconds.jsonl'
def append(**x):
 with ledger.open('a') as f:
  print(json.dumps(dict(phase=phase,**x)),file=f,flush=True);os.fsync(f.fileno())
def remaining():
 events=[json.loads(l) for l in ledger.read_text().splitlines()] if ledger.exists() else []
 assert len(events)%2==0
 return (180 if phase=='screen' else 300)-sum(e['seconds'] for e in events[1::2])
def sha(b):return hashlib.sha256(b).hexdigest()
def save(path,v):
 with path.open('x') as f:json.dump(v,f,sort_keys=True,indent=2)
flags={'C0':'0000','cv':'0000','A':'1000','A2':'1100','A3':'1010','combo':'1110','B':'0001','comboB':'1111'}
root=Path(cfg['root'])
paths=[root/'build'/k for k in ('audit','custom_benchmark')]+list((root/'v1.5/source').glob('*.cl'))+[args.config,Path(__file__),Path(cfg['env']),Path(cfg['exclude'])]
fingerprint={str(p):sha(p.read_bytes()) for p in paths}
freeze=out/'freeze.json'
if phase=='holdout':
 frozen=json.loads(freeze.read_text())
 assert frozen['fingerprint']==fingerprint and frozen['candidate']
 assert cfg['provenance'] in ('independent','correlated-unused')
else:assert not freeze.exists()
data=Path(cfg[phase])
names=(data/'pairs.txt').read_text().splitlines()
n=len(names)-2
assert n>0 and len(set(names))==len(names)
pairs=list(csv.DictReader((data/'pairs.csv').open()))
assert [p['name'] for p in pairs]==names
hashes=[]
for p in pairs:
 for side in ('left','right'):
  h=sha((data/side/p['name']).read_bytes());assert h==p[side+'_sha256'];hashes.append(h)
if phase=='holdout':
 excluded=set(frozen['images'])
 for p in csv.DictReader(open(cfg['exclude'])):excluded.update([p['left_sha256'],p['right_sha256']])
 assert not excluded.intersection(hashes)
gold=json.loads((data/'gold.json').read_text())
assert set(names)==set(gold)
def decode(b):
 f=io.BytesIO(b);result={}
 def take(dtype,count):
  a=np.frombuffer(f.read(np.dtype(dtype).itemsize*count),dtype);assert len(a)==count;return a
 for name in names:
  m={}
  for k in ('rawL','rawR','L','R'):
   a=take('<i2',816*608);m[k]=a;m[k+'Invalid']=a<(-2048 if k.endswith('R') else 0)
  m['lr']=take('u1',816*608);c=m['counts']=take('<u8',7);m['xyz']=take('<f4',3*int(c[2]))
  m['valid']=(m['lr']==3)&(m['L']>=787.227992004*.0655234461799*16/8)&(m['L']<=787.227992004*.0655234461799*16/.4)
  assert m['valid'].sum()==c[2]
  result[name]={k:sha(v) for k,v in m.items()}
 assert not f.read()
 return result
def run(tag,audit=False):
 mode='audit' if audit else 'speed'
 key=out/(phase+'-'+tag+'-'+mode)
 estimate=cfg['estimates'].get(tag+'-'+mode,cfg['estimates'][phase])
 assert estimate>0 and remaining()>estimate+2,'insufficient budget'
 limit=min(remaining()-2,estimate*1.5)
 cv=tag=='cv'
 env=dict(PATH='/usr/bin:/bin',HOME=str(out.resolve()),OPENBLAS_NUM_THREADS='1',ACE_UNAV_TRACE='summary')
 a,h,p,b=flags[tag]
 if not cv:
  env.update(x.split('=') for x in Path(cfg['env']).read_text().split() if x!='export')
  env.update(SGBM_CL_DEVICE='Mali',SGBM_CONFIG_TRACE='1',SGBM_PAIR_COST_REUSE=a,SGBM_PAIR_PATCH_V2=h,SGBM_PAIR_PARALLEL_POST=p,SGBM_UD_WTA_V2=b,SGBM_PAIR_AUDIT=str(int(audit)))
 cmd=[str(root/'build'/('audit' if audit else 'custom_benchmark')),str(data),'2' if cv else '4','1','2',str(n),'128','opencv' if cv else 'gpu_stream','3','0']
 with key.with_suffix('.log').open('xb') as err:
  append(cmd=cmd,env=env,estimate=estimate,timeout=limit,tag=tag,mode=mode)
  start=time.monotonic();rc=None;ok=False
  try:
   r=subprocess.run(cmd,env=env,timeout=limit,stdout=subprocess.PIPE,stderr=err);rc=r.returncode
   if not audit:key.with_suffix('.csv').write_bytes(r.stdout)
   log=key.with_suffix('.log').read_text()
   assert rc==0 and f'unique_pairs={n+2} total_replay={n+2}' in log and f'produced={n+2} rejected=0 processing_failures=0 output_failures=0' in log
   if not cv:
    assert all(k in log for k in ['selected=Mali','no fallback','overlap=1 speckle_opt=1 shared=1','tile=32 ring=1 D=128 K=5','slide_y=4','fmode_eff=1 fuse_sub_wg=8'])
    caps=dict(re.findall(r'kernel=(\w+) max_wg=(\d+)',log))
    need={'path_ud_wta8_v2' if b=='1' else 'path_ud_wta8_16':16}
    if a=='1':
     need['pair_gather']=256
     need.update({'pair_patch_v2':16,'pair_patch_v2_vertical':16} if h=='1' else {'pair_patch':16})
    assert all(int(caps[k])>=v for k,v in need.items())
    for k,v in zip(('A','A2','A3','B'),flags[tag]):
     assert log.count(k+'_eff='+v+' ')==(n+2)*(1 if k=='A3' or a=='1' else 2)
    assert log.count('pair_patch='+str(19*int(a))+' ')==(n+2)*(1 if a=='1' else 2)
   banner=b'arm_release_ver: g24p0-00eac0, rk_so_ver: 10\n'
   buf=r.stdout[len(banner):] if r.stdout.startswith(banner) else r.stdout
   if audit:
    result=decode(buf);save(key.with_suffix('.json'),result)
    for name in names:
     assert {'L','R','lr','counts','xyz'}<=gold[name].keys()
     for k,v in gold[name].items():assert result[name][k]==v,(name,k,v,result[name][k])
    if tag!='C0':assert result==json.loads((out/(phase+'-C0-audit.json')).read_text())
   else:
    rows=list(csv.DictReader(io.StringIO(buf.decode())))
    assert [int(x['frame']) for x in rows]==list(range(n))
    if not cv:assert all(int(x['left_events_profiled'])==int(x['right_events_profiled'])==0 for x in rows)
    result={k:statistics.mean(float(x[k]) for x in rows) for k in ['submit_wait_ms','cpu_ms','worker_wait_ms']}
    t,c=result['submit_wait_ms'],result['cpu_ms']
    result.update(stage1=t<=750 and c<=150,long_term=t<=500 and c<=250)
    print(tag,result,flush=True)
   ok=True;return result
  finally:append(seconds=time.monotonic()-start,rc=rc,ok=ok)
scores={}
def qualify(tag):
 try:
  speed=run(tag)
  if tag!='cv':run(tag,True)
  scores[tag]=speed
 except Exception as exc:
  print('excluded',tag,repr(exc),flush=True)
  if tag=='C0':raise
if phase=='screen':
 save(out/'rules.json',dict(fingerprint=fingerprint,rule='exact audit, >=5% faster than C0, minimum mean latency then CPU then name',images=hashes))
 for tag in ('C0','cv','A','A2'):qualify(tag)
 for tag in cfg['optional']:
  assert tag in ('A3','combo','B','comboB')
  if flags[tag][2]=='1' and scores.get('A',{}).get('worker_wait_ms',0)<cfg['min_wait_ms']:continue
  qualify(tag)
 eligible=[(v['submit_wait_ms'],v['cpu_ms'],k) for k,v in scores.items() if k not in ('cv','C0') and v['submit_wait_ms']<=.95*scores['C0']['submit_wait_ms']]
 save(freeze,dict(candidate=min(eligible)[2] if eligible else None,scores=scores,fingerprint=fingerprint,images=hashes))
else:
 save(out/'holdout-start.json',dict(images=hashes,provenance=cfg['provenance']))
 candidate=frozen['candidate']
 for tag in ('C0',candidate,'cv'):qualify(tag)
 save(out/'verdict.json',dict(scores=scores,confirmed=candidate in scores and scores[candidate]['submit_wait_ms']<=.95*scores['C0']['submit_wait_ms'],provenance=cfg['provenance']))
