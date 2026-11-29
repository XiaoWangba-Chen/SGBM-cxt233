from pathlib import Path
import csv,json,hashlib,subprocess,statistics
ROOT=Path('/home/cxt/SB/zjl_uav'); P=ROOT/'sgbm-benchmark-v2.3-integrated'; OUT=Path(__file__).resolve().parents[1]/'experiment-build/v2.4-results/audit'; OUT.mkdir(parents=True,exist_ok=True)
def stats(v):
 s=sorted(v)
 def q(p):
  f=(len(s)-1)*p;i=int(f);return s[i]+(s[min(i+1,len(s)-1)]-s[i])*(f-i)
 return dict(mean=statistics.mean(s),p50=q(.5),p95=q(.95),p99=q(.99),min=min(s),max=max(s))
def rows(f):
 lines=f.read_text().splitlines();i=next(i for i,l in enumerate(lines) if l.startswith('frame,processing_ms,')); n=len(lines[i].split(','))
 return list(csv.DictReader([lines[i]]+[l for l in lines[i+1:] if l.split(',')[0].isdigit() and len(l.split(','))==n]))
result={'copies':[],'runs':[],'git':[]}
for f in (P/'v2.3-tools/results').glob('*.json'):
 m=next((P/'experiment-build/v2.3-results').rglob(f.name));result['copies'].append(dict(name=f.name,equal=m.read_bytes()==f.read_bytes(),sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
for folder in ['screen-20','formal-70','final-525-abab','tile-screening','opencv-comparison']:
 f=next((P/'experiment-build/v2.3-results'/folder).glob('*.json'))
 for x in json.loads(f.read_text()):
  raw=P/'experiment-build/v2.3-results'/folder/'raw'; fs=[raw/((x['device']+'-' if 'device' in x else '')+x['label']+'.csv')];fs=[f for f in fs if f.exists()]; 
  if len(fs)!=1: fs=list(raw.glob('CPU-'+x['label']+'.csv'))
  if len(fs)!=1: result['runs'].append(dict(label=x['label'],missing_csv=True)); continue
  r=rows(fs[0]); columns={k:stats([float(t[k]) for t in r]) for k in r[0]};pairs={k[5:]:stats([float(t[k])+float(t['right_'+k[5:]]) for t in r]) for k in r[0] if k.startswith('left_') and 'right_'+k[5:] in r[0] and k[5:] not in ['device_bytes','events_profiled','bt_scratch_allocated','fast_queue_active'] and not k[5:].startswith('active_')}
  rec=dict(folder=folder,label=x['label'],device=x.get('device','CPU'),n=len(r),raw=str(fs[0]),sha256=hashlib.sha256(fs[0].read_bytes()).hexdigest(),columns=columns,pairs=pairs,summary_processing=x['processing_ms'],delta={k:columns['processing_ms'][k]-x['processing_ms'][k] for k in ['mean','p50','p95','p99']},active=x.get('active_config'),telemetry=x.get('telemetry'))
  result['runs'].append(rec)
for name in ['formal-opencv-best','formal-neon-best','priority-gpu-preview']:
 p=ROOT/'sgbm-benchmark-v2.0/results-v2.0/remote';f=p/(name+'.csv');r=rows(f);result['runs'].append(dict(folder='RK3576-history',label=name,n=len(r),raw=str(f),sha256=hashlib.sha256(f.read_bytes()).hexdigest(),columns={k:stats([float(t[k]) for t in r]) for k in r[0]},metadata=json.loads((p/(name+'.json')).read_text())))
for d in sorted(ROOT.glob('sgbm-benchmark-v2*')):
 if not (d/'.git').exists():continue
 def git(*a):return subprocess.check_output(['git','-C',str(d),*a],text=True).strip()
 result['git'].append(dict(path=str(d),head=git('rev-parse','HEAD'),status=git('status','--short'),branch=git('branch','--show-current')))
result['ai1_speckle_recheck']={}
for variant,labels in [('base',['A1','A2']),('opt',['B1','B2'])]:
 r=[]
 for label in labels:r+=rows(ROOT/'sgbm-benchmark-v2.3-cpu-post/AI1_V23/results'/f'rtx-{label}.csv')
 result['ai1_speckle_recheck'][variant]={'n':len(r),'processing_mean':statistics.mean(float(t['processing_ms']) for t in r),'speckle_mean':statistics.mean(float(t['left_speckle_ms'])+float(t['right_speckle_ms']) for t in r),'cpu_mean':statistics.mean(float(t['cpu_ms']) for t in r)}
(OUT/'V24_AUDIT_DATA.json').write_text(json.dumps(result,indent=2))
for r in result['runs']:
 if 'columns' in r and r['folder'] in ['final-525-abab','opencv-comparison','RK3576-history','tile-screening']:
  print(r['label'],r['n'],{k:round(v,3) for k,v in r['columns']['processing_ms'].items()},'cpu',round(r['columns']['cpu_ms']['mean'],3))
print('max summary delta',max(abs(v) for r in result['runs'] for v in r.get('delta',{}).values()))
