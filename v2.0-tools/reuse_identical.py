import json,time,shutil
from pathlib import Path
O=Path('/home/hzhy/sgbm-benchmark/rk3576-v2.0/results')
while not (O/'SUITE_COMPLETE').exists():
 try:chosen=json.loads((O/'chosen.json').read_text())
 except (OSError,ValueError):time.sleep(1);continue
 for dst in ['speed','memory','balance']:
  target=O/('formal-gpu-'+dst+'.json')
  if target.exists():continue
  for src in ['speed','memory','balance']:
   source=O/('formal-gpu-'+src+'.json')
   if src==dst or not source.exists():continue
   a,b=chosen[src],chosen[dst]
   if (a['tile'],a['wg'])!=(b['tile'],b['wg']):continue
   try:d=json.loads(source.read_text())
   except ValueError:continue
   if d.get('exit_code')!=0 or d.get('frames_completed')!=525:continue
   sourceLabel=d['label'];targetLabel='formal-gpu-'+dst
   for suffix in ['.csv','.log','.telemetry.json']:
    shutil.copy2(O/(sourceLabel+suffix),O/(targetLabel+suffix))
   d['label']=targetLabel;d['reused_identical_measurement_from']=sourceLabel;target.write_text(json.dumps(d,indent=2));print('Reuse identical configuration',sourceLabel,'for',targetLabel,flush=True);break
 time.sleep(1)
