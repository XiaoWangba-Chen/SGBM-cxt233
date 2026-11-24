import json,subprocess,sys
from pathlib import Path
R=Path(__file__).resolve().parent/'results';selection={}
if not (R/'final-tune-clblock-tile64.json').exists():subprocess.run([sys.executable,str(R.parent/'run_final_tuning.py')],check=True)
for backend,prefix in [('clbt','final-tune-clbt-tile'),('clblock','final-tune-clblock-tile')]:
 candidates=[]
 for p in R.glob(prefix+'*.json'):
  d=json.loads(p.read_text())
  if isinstance(d,dict) and d.get('prefetch')==1:candidates.append(d)
 best=min(candidates,key=lambda d:d['processing_ms']['median'])
 selection[backend]={k:best.get(k,0) for k in ['tile','layout','wg','prefetch','compact']}
 print(backend,best['label'],best['processing_ms'],selection[backend])
(R/'selected.json').write_text(json.dumps(selection,indent=2))
