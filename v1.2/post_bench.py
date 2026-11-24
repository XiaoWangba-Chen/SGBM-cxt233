from run_bench import run
from pathlib import Path
import json
R=Path(__file__).resolve().parent
selected=json.loads((R/'results/selected.json').read_text())
for backend in ['clbt','clblock']:
 for prefetch in [0,1]:
  config=selected[backend].copy();config['prefetch']=prefetch
  run(f'final-prefetch-{backend}-{prefetch}',backend,**config)
config=selected['clblock'].copy();config['compact']=0
run('final-block-int32','clblock',**config)
# Validate the exact tile/packing configurations chosen for the 525-frame runs.
for backend in ['clbt','clblock']:
 run('q4-selected-'+backend,backend,frames=35,warmup=0,profile=False,q4=R/'q4-custom',**selected[backend])
