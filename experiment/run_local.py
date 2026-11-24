import csv,json,os,subprocess,time,resource
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent; BIN=ROOT/'experiment-build/custom_benchmark'; DATA=ROOT/'next-20261123/data-hover35'; OUT=ROOT/'experiment/results'; OUT.mkdir(exist_ok=True)
for backend in ['opencv','scalar']:
 for profile in [False,True]:
  label=f'{backend}-816x608-d128-{"profile" if profile else "plain"}'
  env=os.environ.copy();env['SGBM_PROFILE']='1' if profile else '';env['SGBM_BUILD_INFO']='1'
  # Plain run suppresses stage timing, preserving the default algorithm and timing path.
  if not profile:env.pop('SGBM_PROFILE',None)
  # The existing recorded set has 35 frames, so use all available frames with 5 warmups.
  cmd=[str(BIN),str(DATA),'4','1','5','30','128',backend,'3','0']
  t=time.monotonic()
  with open(OUT/(label+'.csv'),'w') as o,open(OUT/(label+'.log'),'w') as e:
   p=subprocess.run(cmd,stdout=o,stderr=e,env=env)
  if p.returncode: raise SystemExit(f'{label} failed {p.returncode}')
  rows=list(csv.DictReader(open(OUT/(label+'.csv'))))
  rows=[r for r in rows if r.get('frame','').isdigit()]
  assert len(rows)==30, (label,len(rows))
  def pct(a,q):
   a=sorted(a);x=(len(a)-1)*q;i=int(x);j=min(i+1,len(a)-1);return a[i]+(a[j]-a[i])*(x-i)
  entry={'label':label,'command':cmd,'profile':profile,'frames':len(rows),'warmup':5,'wall_s':time.monotonic()-t}
  for k in ['processing_ms','submit_wait_ms','cpu_ms']:
   a=[float(r[k]) for r in rows];entry[k]={'mean':sum(a)/len(a),'median':pct(a,.5),'p95':pct(a,.95),'p99':pct(a,.99)}
  entry['cpu_percent_one_core']=100*sum(float(r['cpu_ms']) for r in rows)/sum(float(r['submit_wait_ms']) for r in rows)
  entry['peak_rss_mib']=int([x for x in open(OUT/(label+'.log')) if 'peak_rss_kib=' in x][-1].split('peak_rss_kib=')[1].split()[0])/1024
  entry['output_summary']={k:sum(int(r[k]) for r in rows) for k in ['sampled','matched','valid']}
  if profile:
   stages=['prep','bt','window','aggregate','select','speckle','convert']; vals={}
   for s in stages:
    x=[float(r['left_'+s+'_ms'])+float(r['right_'+s+'_ms']) for r in rows];vals[s]={'mean_ms':sum(x)/len(x),'share_of_processing_pct':100*(sum(x)/len(x))/entry['processing_ms']['mean']}
   for k in ['remap_ms','pair_ms','post_ms']:
    x=[float(r[k]) for r in rows];vals[k]={'mean_ms':sum(x)/len(x),'share_of_processing_pct':100*(sum(x)/len(x))/entry['processing_ms']['mean']}
   entry['stages']=vals
  (OUT/(label+'.json')).write_text(json.dumps(entry,indent=2))
  print(label,entry['processing_ms'],entry['cpu_percent_one_core'],entry['peak_rss_mib'],flush=True)
