import sys,csv,statistics,json
from pathlib import Path
d=Path(sys.argv[1])
data=list(csv.DictReader(open(d/'means.csv')))
keys='submit_wait_ms processing_ms cpu_ms worker_wait_ms host_overlap_ms post_overlap_ms post_tail_ms left_speckle_ms right_speckle_ms right_gather_ms right_patch_ms right_cost_ms left_device_bytes speckle_workspace_bytes'.split()
def save(name,rows):
 if not rows:return
 with (d/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def show(name,row):print(name,*[round(row[k],4) for k in keys])
print(*keys)
diff=[]
for phase in ('diag','fast1','fast2','fast3','fast4'):
 r={x['group']:{k:float(x[k]) for k in keys} for x in data if x['phase']==phase}
 for tag,v in r.items():show(phase+' '+tag,v)
 if phase=='diag':continue
 for name,terms in [('A2-A',[('A2',1),('A',-1)]),('A3-A',[('A3',1),('A',-1)]),('combo-A',[('A2+A3',1),('A',-1)]),('combo-C0',[('A2+A3',1),('C0',-1)]),('interaction',[('A2+A3',1),('A2',-1),('A3',-1),('A',1)])]+[(g+' vs C0',[(g,1),('C0',-1)]) for g in r if g!='C0']:
  if all(t in r for t,c in terms):
   diff.append(dict(phase=phase,contrast=name,**{k:sum(c*r[t][k] for t,c in terms) for k in keys}))
save('deltas.csv',diff)
allrows=[]
for tag in dict.fromkeys(x['group'] for x in data):
 rows=[x for x in data if x['phase'].startswith('fast') and x['group']==tag]
 if not rows:continue
 ref=[x for x in data if x['phase'] in [v['phase'] for v in rows] and x['group']=='C0']
 avg={k:statistics.mean(float(x[k]) for x in rows) for k in keys}
 show(tag,avg)
 if len(ref)!=len(rows):continue
 delta=[float(x['submit_wait_ms'])-float(y['submit_wait_ms']) for x,y in zip(rows,ref)]
 gain=-100*sum(delta)/sum(float(y['submit_wait_ms']) for y in ref)
 allrows.append(dict(group=tag,rounds=len(rows),gain_pct=gain,priority=len(rows) in (2,4) and max(delta)<0 and gain>=5,peak_rss_kib=max(int(x['rss_kib']) for x in rows),**avg))
save('overall.csv',allrows)
print('seconds',sum(json.loads(x)['seconds'] for x in open('seconds.jsonl')))
