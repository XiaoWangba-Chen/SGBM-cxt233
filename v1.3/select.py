#!/usr/bin/env python3
import json
from run_bench import O,run
rows=[json.loads(p.read_text()) for p in O.glob('tune-wg*.json') if not p.name.endswith('.telemetry.json')]
best=min(rows,key=lambda v:v['processing_ms']['median']);config={k:best[k] for k in ['sgm_wg','sgm_tile']}
a=[run(f'confirm-wta{i}','clsgm_wta',wta_layout=i,**config) for i in [0,1]]
config['wta_layout']=min(a,key=lambda v:v['processing_ms']['median'])['wta_layout']
(O/'selected.json').write_text(json.dumps({'clbt':dict(tile=32,compact=0),'clblock':dict(tile=8,compact=1),'clsgm':config,'clsgm_wta':config},indent=2))
