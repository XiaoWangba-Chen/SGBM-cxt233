"""Read-only telemetry summaries. No physical memory or process GPU attribution."""
import bisect,json,re,statistics
from pathlib import Path
class Resources:
 def __init__(self,root):
  self.root=Path(root);self.global_samples=[]
  p=self.root/'global-telemetry.jsonl'
  if p.exists():
   for line in p.open():
    try:self.global_samples.append(json.loads(line))
    except (ValueError,KeyError):pass
  self.global_samples.sort(key=lambda x:x['time']);self.times=[x['time'] for x in self.global_samples]
 @staticmethod
 def numbers(txt):return [int(x) for x in re.findall(r'\d+',txt or '')]
 @staticmethod
 def summary(a):
  return dict(mean=statistics.mean(a),min=min(a),max=max(a),first=a[0],last=a[-1]) if a else None
 def get(self,d):
  p=self.root/(d['label']+'.telemetry.json')
  if not p.exists():return {}
  samples=json.loads(p.read_text());series={};proc_pid=None
  def push(key,value):series.setdefault(key,[]).append(value)
  for sample in samples:
   v=sample['values'];t=sample['seconds']
   for key,pattern in [('rss_mib',r'VmRSS'),('pss_mib',r'Pss'),('memavailable_mib',r'MemAvailable')]:
    source=next((x for k,x in v.items() if k.endswith('/status' if key=='rss_mib' else '/smaps_rollup' if key=='pss_mib' else '/meminfo')),None)
    match=re.search(r'^'+pattern+r':\s+(\d+)',source or '',re.M)
    if match:
     value=int(match[1])/1024;push(key,value)
     if t>=60:push(key+'_steady',value)
     if t>=max(60,d['wall_s']-60):push(key+'_last60',value)
     if 60<=t<120:push(key+'_first_steady60',value)
   for k,x in v.items():
    if '/thermal_zone' in k and x:push(k,int(x)/1000)
    if k.endswith('/scaling_cur_freq') and x:push(k,int(x)/1000)
    if re.match(r'/proc/\d+/status$',k):proc_pid=k.split('/')[2]
  out={k:self.summary(a) for k,a in series.items()}
  for key in ['rss_mib','pss_mib','memavailable_mib']:
   first=series.get(key+'_first_steady60',[]);last=series.get(key+'_last60',[])
   out[key+'_steady_median_change']=statistics.median(last)-statistics.median(first) if first and last else None
  start=d.get('start_epoch');end=d.get('end_epoch')
  if end is None:end=p.stat().st_mtime
  if start is None:start=end-d['wall_s']
  group=self.global_samples[bisect.bisect_left(self.times,start):bisect.bisect_right(self.times,end)]
  out['window']={'start':start,'end':end,'global_samples':len(group),'process_pid':proc_pid}
  gs={}
  for sample in group:
   for key,value in sample['values'].items():
    if not isinstance(value,str):continue
    if any(k in key for k in ['cur_freq','max_freq','/temp','/cur_state','gpu_mem','/load','utilisation']):
     ns=self.numbers(value)
     if ns:gs.setdefault(key,[]).append(ns[0])
  out['global_driver_raw']={k:self.summary(a) for k,a in gs.items()}
  # System core occupancy includes every process. First eight fields avoid guest double count.
  cores={}
  if len(samples)>1:
   endpoints=[]
   for sample in [samples[0],samples[-1]]:
    c={}
    for line in (sample['values'].get('/proc/stat') or '').splitlines():
     fields=line.split()
     if fields and re.fullmatch(r'cpu[0-7]',fields[0]):c[fields[0]]=[int(x) for x in fields[1:9]]
    endpoints.append(c)
   for core in endpoints[0].keys() & endpoints[1].keys():
    delta=[b-a for a,b in zip(endpoints[0][core],endpoints[1][core])];total=sum(delta)
    if total>0 and min(delta)>=0:cores[core]=100*(total-delta[3]-delta[4])/total
  out['system_core_busy_percent']=cores
  out['system_big_sum_percent']=sum(cores.get('cpu'+str(i),0) for i in range(4,8)) if cores else None
  out['system_little_sum_percent']=sum(cores.get('cpu'+str(i),0) for i in range(4)) if cores else None
  return out
