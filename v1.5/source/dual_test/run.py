import csv, hashlib, io, json, os, re, statistics, subprocess, sys, time
from pathlib import Path
import numpy as np
import cv2
if not __debug__: raise RuntimeError("assertions required")
E=Path(__file__).resolve().parent
R=E.parent/'rk3576-short-20261215'
G=R/'adb-gold/gold'
out=E/sys.argv[1]
out.mkdir()
sha=lambda b:hashlib.sha256(b).hexdigest()
S=E.parent/'sgbm-benchmark-v2.4-ai2-acceptance/v1.5/source'
with (out/'hashes').open('x') as f:
 for p in [E/'base/build/audit',E/'build/audit',E/'build/custom_benchmark',*sorted(S.glob('*.cl')),R/'pairs.csv',G/'mapping.csv',G/'SHA256SUMS']:
  print(sha(p.read_bytes()),p,file=f)
with (out/'gold.log').open('x') as f:
 subprocess.run(['sha256sum','-c','SHA256SUMS'],cwd=G,stdout=f,check=True)
pairs=[p for p in csv.DictReader(open(R/'pairs.csv')) if p['set']=='screen']
names=[p['name'] for p in pairs]
assert len(set(names))==7 and names==(R/'screen/pairs.txt').read_text().splitlines()
mapping=list(csv.DictReader(open(G/'mapping.csv')))
def masks(m):
 for k in list(m):
  if k in ('L','R','rawL','rawR'):m[k+'Invalid']=m[k]<(-2048 if k.endswith('R') else 0)
 c=m['counts']
 assert c[1]==(m['lr']==3).sum() and c[6]==(m['lr']==2).sum()
 m['valid']=(m['lr']==3)&(m['L']>=787.227992004*.0655234461799*16/8)&(m['L']<=787.227992004*.0655234461799*16/.4)
 assert m['valid'].sum()==c[2]
 return m
gold=[]
for i,p in enumerate(pairs):
 assert int(p['index'])==i-2
 for side in ['left','right']:
  path=R/'screen'/side/p['name']
  assert sha(path.read_bytes())==p[side+'_sha256']
  a=cv2.imread(str(path),-1);assert a.shape==(608,816) and a.dtype==np.uint8
 m={}
 for k,suffix in zip(['L','R','lr','depth'],['side0.png','side1.png','lr.png','depth.bin']):
  rel=f'screen/frame{i}-{suffix}';path=G/rel
  assert dict(set='screen',input=names[i],archive=f'frame{int(names[i][:-4])}-{suffix}',copy=rel,sha256=sha(path.read_bytes())) in mapping
  if k=='depth':
   a=np.fromfile(path,'<f4');c=a[:7].astype('<u8');assert np.array_equal(c,a[:7]) and len(a)==7+3*int(c[2])
   m.update(counts=c,xyz=a[7:].reshape(-1,3))
  else:
   a=cv2.imread(str(path),-1);assert a.shape==(608,816) and a.dtype==(np.uint8 if k=='lr' else np.uint16)
   m[k]=a if k=='lr' else (a.astype('i4')-32768).astype('<i2')
 gold.append(masks(m))
def decode(b):
 f=io.BytesIO(b);res=[]
 def take(dtype,count):
  a=np.frombuffer(f.read(np.dtype(dtype).itemsize*count),dtype);assert len(a)==count,(name,dtype,count,len(a));return a
 for name in names:
  m={k:take('i2',816*608).reshape(608,816) for k in ['rawL','rawR','L','R']}
  m['lr']=take('u1',816*608).reshape(608,816);c=m['counts']=take('u8',7)
  m['xyz']=take('f4',int(c[2])*3).reshape(-1,3)
  res.append(masks(m))
 assert not f.read(1)
 return res
def compare(tag,data,ref,source):
 for i,(m,t) in enumerate(zip(data,ref)):
  for k,b in t.items():
   a=m[k]
   assert a.shape==b.shape and a.dtype==b.dtype,(tag,i,k,a.shape,b.shape)
   if sha(a)!=sha(b):
    coord=tuple(np.argwhere(a.view('u4')!=b.view('u4') if k=='xyz' else a!=b)[0])
    raise ValueError((tag,source,i,names[i],k,coord,'expected',b[coord],'actual',a[coord]))
   print(tag,source,i,names[i],k,a.nbytes,sha(a),sep=',',file=checks,flush=True)
def run(tag,phase,mode=1):
 audit=phase=='audit';diag=phase=='diag'
 key=out/(phase+'-'+tag)
 a=int(tag in ['A','AB']);b=int(tag in ['B','AB']);ctrl=int(tag=='control')
 env=dict(ACE_UNAV_TRACE='summary',PATH=os.environ['PATH'],HOME=os.environ['HOME'],OPENBLAS_NUM_THREADS='1')
 env.update(x.split('=') for x in (R/'j8.env').read_text().split())
 assert env|dict(x.split('=') for x in (R/'explore/C0.env').read_text().split() if x!='export')==env
 env.update(SGBM_CL_DEVICE='NVIDIA GeForce RTX 4060 Laptop GPU',SGBM_CONFIG_TRACE='1',SGBM_PAIR_COST_REUSE=str(a),SGBM_UD_WTA_V2=str(b),SGBM_PAIR_CONTROL=str(ctrl),SGBM_SGM_FUSE_WTA=str(mode))
 if audit:env.update(SGBM_PAIR_AUDIT="1")
 if diag:env.update(SGBM_PROFILE='1',SGBM_CL_LIGHT_EVENTS='0',SGBM_TIMELINE_TRACE='1')
 exe=E/('base/build/audit' if tag=='original' else 'build/audit' if audit else 'build/custom_benchmark')
 w,n=(0,1) if mode!=1 else (2,5)
 cmd=[str(exe),str(R/'screen'),'4','1',str(w),str(n),'128','gpu_stream','3','0']
 start=time.monotonic()
 with key.with_suffix('.log').open('xb') as err:
  r=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=err,timeout=18)
 log=key.with_suffix('.log').read_text()
 with (out/'runs.jsonl').open('a') as f:print(json.dumps(dict(cmd=cmd,env=env,seconds=time.monotonic()-start,rc=r.returncode,key=key.name,bytes=len(r.stdout))),file=f)
 assert r.returncode==0 and f'unique_pairs={w+n} total_replay={w+n}' in log and f'produced={w+n} rejected=0 processing_failures=0 output_failures=0' in log,key
 assert all(x in log for x in ['selected='+env['SGBM_CL_DEVICE'],'actual_custom_kernel=10 ','overlap=1 speckle_opt=1 shared=1','tile=32 ring=1 D=128 K=5 narrow=1','bt_fusion=16','slide_y=4','bidir_h=1',f'fmode_req={mode} '])
 if mode==1:
  assert 'fmode_eff=1 fuse_sub_wg=8' in log
  if tag!='original':
   lines=[dict(x.split('=') for x in l.split()[1:]) for l in log.splitlines() if l.startswith('dual ')]
   assert len(lines)==(w+n)*(1 if a or ctrl else 2)
   for j,l in enumerate(lines):
    assert l['ud']==('path_ud_wta8_v2' if b else 'path_ud_wta8_16')
    assert int(l['B_req'])==int(l['B_eff'])==b and int(l['A_req'])==int(l['A_eff'])==a
    assert int(l['fused_calls'])==(38 if a or ctrl else 19)
    assert int(l['pair_gather'])==int(l['pair_patch'])==19*a and int(l['independent_tiles'])==19*ctrl
    assert int(l['gpu_counts'])==a*int(audit)
    if a or ctrl:
     assert int(l['eligible'])==78867*608 and int(l['reused'])==a*78867*608 and int(l['recomputed'])+int(l['reused'])==688*128*608
    else:assert int(l['N'])==689-j%2
 if audit:return decode(r.stdout)
 key.with_suffix('.csv').write_bytes(r.stdout)
 rows=list(csv.DictReader(io.StringIO(r.stdout.decode())))
 assert [int(x['frame']) for x in rows]==list(range(n))
 for x in rows:
  for side in ['left','right']:
   assert int(x[side+'_events_profiled'])==int(diag)
   if mode==1:assert int(x[side+'_active_fmode'])==1 and int(x[side+'_launches'])>0
   if diag and mode==1:assert float(x[side+'_path2'])>0
  if diag and a:assert float(x['right_gather_ms'])>0 and float(x['right_patch_ms'])>0
 return dict(group=tag,phase=phase,rss_kib=int(re.search('peak_rss_kib=(\\d+)',log)[1]),**{k:statistics.mean(float(x[k]) for x in rows) for k in rows[0]})
with (out/'checks.csv').open('x') as checks:
 print('group,source,frame,name,field,bytes,sha256',file=checks)
 for tag in ['original','C0','A','B','AB','control']:
  data=run(tag,'audit')
  compare(tag,data,gold,'gold')
  if tag=='original':original=data
  else:compare(tag,data,original,'original')
  if tag=='C0':base=data
  elif tag!='original':compare(tag,data,base,'C0')
  print(tag,'audit passed',flush=True)
results=[]
for m in [0,2,3]:results.append(run('mode'+str(m),'diag',m))
for phase,order in [('diag',['AB','C0','B','control','A']),('fast1',['C0','AB','A','B','control']),('fast2',['control','B','A','AB','C0'])]:
 for tag in order:
  x=run(tag,phase);results.append(x)
  print(phase,tag,x['submit_wait_ms'],x['cpu_ms'],flush=True)
with (out/'means.csv').open('x') as f:
 writer=csv.DictWriter(f,fieldnames=results[0].keys());writer.writeheader();writer.writerows(results)
