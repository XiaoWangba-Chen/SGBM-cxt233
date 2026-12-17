from budget import timed,remaining
groups={'C0':'0000','control':'0000','A':'1000','A2':'1100','A3':'1010','A2+A3':'1110','B':'0001','A2+A3+B':'1111'}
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
 a,h,p,b=map(int,groups.get(tag,'0000'));ctrl=int(tag=='control')
 env=dict(ACE_UNAV_TRACE='summary',PATH=os.environ['PATH'],HOME=os.environ['HOME'],OPENBLAS_NUM_THREADS='1')
 env.update(x.split('=') for x in (R/'j8.env').read_text().split())
 assert env|dict(x.split('=') for x in (R/'explore/C0.env').read_text().split() if x!='export')==env
 env.update(SGBM_PAIR_PATCH_V2=str(h),SGBM_PAIR_PARALLEL_POST=str(p),SGBM_CL_DEVICE='NVIDIA GeForce RTX 4060 Laptop GPU',SGBM_CONFIG_TRACE='1',SGBM_PAIR_COST_REUSE=str(a),SGBM_UD_WTA_V2=str(b),SGBM_PAIR_CONTROL=str(ctrl),SGBM_SGM_FUSE_WTA=str(mode))
 if audit:env.update(SGBM_PAIR_AUDIT="1")
 if diag:env.update(SGBM_PROFILE='1',SGBM_CL_LIGHT_EVENTS='0',SGBM_TIMELINE_TRACE='1')
 exe=E/('base/build/audit' if tag=='original' else 'build/audit' if audit else 'build/custom_benchmark')
 w,n=(0,1) if mode!=1 else (2,5)
 cmd=[str(exe),str(R/'screen'),'4','1',str(w),str(n),'128','gpu_stream','3','0']
 r=timed(key.name,cmd,env,key.with_suffix('.log'))
 log=key.with_suffix('.log').read_text()
 if not audit:key.with_suffix('.csv').write_bytes(r.stdout)
 assert r.returncode==0 and f'unique_pairs={w+n} total_replay={w+n}' in log and f'produced={w+n} rejected=0 processing_failures=0 output_failures=0' in log,key
 assert all(x in log for x in ['selected='+env['SGBM_CL_DEVICE'],'actual_custom_kernel=10 ','overlap=1 speckle_opt=1 shared=1','tile=32 ring=1 D=128 K=5 narrow=1','bt_fusion=16','slide_y=4','bidir_h=1',f'fmode_req={mode} '])
 if mode==1:
  assert 'fmode_eff=1 fuse_sub_wg=8' in log
  if tag!='original':
   posts=[dict(x.split('=') for x in l.split()[1:]) for l in log.splitlines() if l.startswith('post ')]
   assert len(posts)==7 and all(int(z['A3_req'])==int(z['A3_eff'])==p and z['left_calls']==z['right_calls']=='1' for z in posts)
   lines=[dict(x.split('=') for x in l.split()[1:]) for l in log.splitlines() if l.startswith('dual ')]
   assert len(lines)==(w+n)*(1 if a or ctrl else 2)
   for j,l in enumerate(lines):
    assert int(l['A2_req'])==int(l['A2_eff'])==h
    assert int(l['vertical_calls'])==19*h and int(l['segments'])==745*h
    assert l['patch_kernel']==('pair_patch_v2+pair_patch_v2_vertical' if h else 'pair_patch' if a else 'off')
    assert int(l['audit_bt'])==a*int(audit)*(8329068 if h else 31453740)
    assert l['ud']==('path_ud_wta8_v2' if b else 'path_ud_wta8_16')
    assert int(l['B_req'])==int(l['B_eff'])==b and int(l['A_req'])==int(l['A_eff'])==a
    assert int(l['fused_calls'])==(38 if a or ctrl else 19)
    assert int(l['pair_gather'])==int(l['pair_patch'])==19*a and int(l['independent_tiles'])==19*ctrl
    assert int(l['gpu_counts'])==a*int(audit)
    if a or ctrl:
     assert int(l['eligible'])==78867*608 and int(l['reused'])==a*78867*608 and int(l['recomputed'])+int(l['reused'])==688*128*608
    else:assert int(l['N'])==689-j%2
 if audit:return decode(r.stdout)
 rows=list(csv.DictReader(io.StringIO(r.stdout.decode())))
 assert [int(x['frame']) for x in rows]==list(range(n))
 for i,x in enumerate(rows):
  assert list(map(int,[x[k] for k in 'sampled matched valid left_positive right_outside lr_candidates lr_rejected'.split()]))==list(gold[i+2]['counts'])
  assert int(x['speckle_workspace_bytes'])==816*608*5*(1+p)
  for side in ['left','right']:
   assert int(x[side+'_events_profiled'])==int(diag)
   if mode==1:assert int(x[side+'_active_fmode'])==1 and int(x[side+'_launches'])>0
   if diag and mode==1:assert float(x[side+'_path2'])>0
  if diag and a:assert float(x['right_gather_ms'])>0 and float(x['right_patch_ms'])>0
  x['right_cost_ms']=sum(float(x['right_'+k]) for k in ['bt_block_fused','box_v','gather_ms','patch_ms'])
 stats={}
 for k in ['submit_wait_ms','processing_ms','cpu_ms']:
  v=[float(x[k]) for x in rows]
  stats[k+'_median']=statistics.median(v);stats[k+'_max']=max(v)
 return dict(group=tag,phase=phase,failed=0,dropped=0,**stats,rss_kib=int(re.search('peak_rss_kib=(\\d+)',log)[1]),**{k:statistics.mean(float(x[k]) for x in rows) for k in rows[0]})
with (out/'checks.csv').open('x') as checks:
 print('group,source,frame,name,field,bytes,sha256',file=checks)
 original=run('original','audit')
 compare('original',original,gold,'gold')
 passed=set()
 def fail(phase,tag):
  import traceback
  with (out/'failures.log').open('a') as f:
   print(phase,tag,file=f);traceback.print_exc(file=f)
  print('FAILED',phase,tag,flush=True)
 for tag in groups:
  try:
   data=run(tag,'audit')
   compare(tag,data,gold,'gold')
   compare(tag,data,original,'original')
   passed.add(tag)
   print(tag,'audit passed',flush=True)
  except Exception:fail('audit',tag)
core=['C0','A','A2','A3','A2+A3']
order=list(groups)
extra=['A2','A','A2+A3','C0','A3']
results=[]
for phase,seq in [('diag',core),('fast1',order),('fast2',order[::-1]),('fast3',extra),('fast4',extra[::-1])]:
 if phase=='fast3' and remaining()<20:break
 for tag in seq:
  if tag not in passed:continue
  if tag in ('B','A2+A3+B','control') and remaining()<14:continue
  try:
   x=run(tag,phase);results.append(x)
   print(phase,tag,x['submit_wait_ms'],x['cpu_ms'],flush=True)
   with (out/'means.csv').open('a') as f:
    writer=csv.DictWriter(f,fieldnames=x.keys())
    if len(results)==1:writer.writeheader()
    writer.writerow(x)
  except Exception:
   fail(phase,tag);passed.discard(tag)
print('remaining',remaining())
