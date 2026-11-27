"""Check timed replay counters against verified frame outputs.
This detects counter/output-count anomalies, not full pixel or coordinate changes.
"""
import csv,json,struct
from pathlib import Path
R=Path(__file__).resolve().parent.parent;O=R/'results-v2.0/remote'
keys=['sampled','matched','valid','left_positive','right_outside','lr_candidates','lr_rejected']
results=[]
for path in sorted(O.glob('*.json')):
 try:d=json.loads(path.read_text())
 except (ValueError,OSError):continue
 if not isinstance(d,dict) or not d.get('metrics') or d.get('exit_code')!=0:continue
 data=O/('q4-opencv' if d['backend']=='opencv' else 'q4-golden')
 if not (data/'frame34-depth.bin').exists():continue
 csvpath=O/(d['label']+'.csv')
 if not csvpath.exists():continue
 raw=csvpath.read_text().splitlines();h=next((i for i,x in enumerate(raw) if x.startswith('frame,processing_ms,')),None)
 if h is None:continue
 rows=list(csv.DictReader([raw[h]]+[x for x in raw[h+1:] if x.split(',')[0].isdigit() and len(x.split(','))==len(raw[h].split(','))]))
 bad=[]
 for row in rows:
  frame=(int(row['frame'])+d['warmup'])%35
  with (data/f'frame{frame}-depth.bin').open('rb') as f:expected=struct.unpack('7f',f.read(28))
  actual=tuple(float(row[k]) for k in keys)
  if actual!=expected:bad.append({'frame':row['frame'],'data_frame':frame,'actual':actual,'expected':expected})
 results.append({'label':d['label'],'checked_rows':len(rows),'counter_mismatches':bad})
(R/'results-v2.0/replay-counter-checks.json').write_text(json.dumps({'scope':'Seven output counters only; not a replacement for full Q4/LR/depth bit comparisons','runs':results},indent=2))
failed=[x for x in results if x['counter_mismatches']]
print('Replay counters checked:',len(results),'runs;',sum(x['checked_rows'] for x in results),'frames;',len(failed),'runs with mismatches')
if failed:raise SystemExit('Counter mismatch; see replay-counter-checks.json')
