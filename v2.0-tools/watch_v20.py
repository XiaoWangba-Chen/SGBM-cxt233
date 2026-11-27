"""Monitor the authorized detached board suite; mirror and finalize when it finishes.
Uses an existing SSH ControlMaster. Stores no authentication secrets.
"""
import json,subprocess,time,tarfile,shutil,sys
from pathlib import Path
R=Path(__file__).resolve().parent.parent;O=R/'results-v2.0';REMOTE='/home/hzhy/sgbm-benchmark/rk3576-v2.0'
SSH=['ssh','-S','/tmp/sgbm-v20-ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','hzhy@192.168.12.67']
def ssh(cmd,**kw):return subprocess.run(SSH+[cmd],**kw)
def record(state):
 state['local_time']=time.strftime('%Y-%m-%d %H:%M:%S%z');(O/'live-status.json').write_text(json.dumps(state,ensure_ascii=False,indent=2));print(json.dumps(state,ensure_ascii=False),flush=True)
errors=0
priority_mirrored=False
while True:
 p=ssh('python3 '+REMOTE+'/status_rk.py',capture_output=True,text=True)
 if p.returncode:
  errors+=1;record({'state':'connection unavailable; no completed result assumed','exit':p.returncode,'stderr':p.stderr.strip(),'consecutive_failures':errors})
  if errors>=10:raise SystemExit('SSH unavailable; existing ControlMaster may require reauthentication')
  time.sleep(60);continue
 errors=0
 try:status=json.loads(p.stdout)
 except ValueError:record({'state':'invalid status output','stdout':p.stdout});raise
 record(status)
 if status.get('thermal_abort'):raise SystemExit('Board thermal watchdog stopped suite')
 if status.get('tail_complete'):break
 if status.get('priority_complete') and not priority_mirrored:
  names=['PRIORITY_COMPLETE','priority-suite.log','wta-priority.stdout','wta-priority.stderr','wta-priority.exit','q4-opencv']
  labels=['formal-neon-best','formal-scalar','priority-gpu-preview','q4-opencv','stability300-gpu-balance']
  labels += ['fixed5-'+x for x in ['opencv-best','neon-best','gpu-balance']]
  labels += ['equal-fps-'+x for x in ['opencv-best','opencv-big','neon-best','gpu-balance']]
  names += [label+suffix for label in labels for suffix in ['.json','.csv','.log','.telemetry.json']]
  snapshot=O/'priority-checkpoint.tar'
  with snapshot.open('wb') as out:grab=ssh('tar -cf - -C '+REMOTE+'/results '+' '.join(names),stdout=out,stderr=subprocess.PIPE)
  if grab.returncode:raise RuntimeError('Priority snapshot failed '+grab.stderr.decode())
  with tarfile.open(snapshot) as tar:tar.extractall(O/'remote')
  for script in ['make_reports.py','quality.py','validate_counts.py','priority_report.py']:
   subprocess.run([sys.executable,str(R/'v2.0-tools'/script)],cwd=R,check=True)
  priority_mirrored=True
  record({'state':'Important tests checkpoint mirrored; full V2.0 still running','checkpoint':str(snapshot)})
 # Waits are in this detached monitor; the interactive tool does not block.
 time.sleep(60)
archive=O/'rk3576-v2.0-raw.tar.gz'
paths=['results']+[f'build/{build}/{name}' for build in ['gpu','cpu-base','cpu-combined'] for name in ['CMakeCache.txt','compile_commands.json']]
with archive.open('wb') as out:
 p=ssh('tar -czf - -C '+REMOTE+' '+' '.join(paths),stdout=out,stderr=subprocess.PIPE)
if p.returncode:raise SystemExit('Archive download failed: '+p.stderr.decode())
stage=O/'download-complete';stage.mkdir(exist_ok=True)
with tarfile.open(archive) as tar:
 # Only known relative paths below remote isolated experiment root are accepted.
 for item in tar.getmembers():
  target=(stage/item.name).resolve()
  if not target.is_relative_to(stage.resolve()):raise RuntimeError('Unexpected archive path')
 tar.extractall(stage)
shutil.copytree(stage/'results',O/'remote',dirs_exist_ok=True)
shutil.copytree(stage/'build',O/'build-configs',dirs_exist_ok=True)
for script in ['make_reports.py','quality.py','finalize_v20.py']:
 subprocess.run([sys.executable,str(R/'v2.0-tools'/script)],cwd=R,check=True)
record({'state':'V2.0 completed','reports':str(R),'archive':str(archive),'V2.1':'not started'})
