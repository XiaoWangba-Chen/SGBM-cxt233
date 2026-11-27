import csv,json
from pathlib import Path
from run_rk import stats
O=Path('/home/hzhy/sgbm-benchmark/rk3576-v2.0/results')
for f in O.glob('gpu-screen-*.json'):
 if f.name.endswith('.telemetry.json'):continue
 d=json.loads(f.read_text())
 if not isinstance(d,dict) or d.get('frames_completed'):continue
 lines=f.with_suffix('.csv').read_text().splitlines();h=next(i for i,x in enumerate(lines) if x.startswith('frame,processing_ms,'));rows=list(csv.DictReader([lines[h]]+[x for x in lines[h+1:] if x.split(',')[0].isdigit()]))
 assert len(rows)==d['frames_requested']
 (O/(f.stem+'.parser-before.json')).write_text(json.dumps(d,indent=2))
 d['frames_completed']=len(rows);d['metrics']={k:stats([float(x[k]) for x in rows]) for k in rows[0] if k!='frame'};d['deadline_misses']=None;d['completed_fps']=1000/d['metrics']['submit_wait_ms']['mean'];d['dropped']=0;d['parser_recovered_from_raw_csv']=True;f.write_text(json.dumps(d,indent=2));print(f.name,len(rows),d['metrics']['processing_ms']['mean'])
