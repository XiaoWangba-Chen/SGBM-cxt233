import glob,json,os,re,time
from pathlib import Path
R=Path('/home/hzhy/sgbm-benchmark/rk3576-v2.0');O=R/'results';s={'time':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'recent':(O/'suite.log').read_text().splitlines()[-3:],'active':[]}
for p in glob.glob('/proc/[0-9]*/cmdline'):
 try:
  cmd=Path(p).read_bytes().split(b'\0');arg0=cmd[0].decode()
  if not arg0.startswith(str(R/'build')) or not arg0.endswith('/custom_benchmark'):continue
  pid=int(p.split('/')[2]);out=Path(os.readlink(f'/proc/{pid}/fd/1'));lines=out.read_text().splitlines(keepends=True);rows=[x for x in lines if x.endswith('\n') and re.match(r'^\d+,',x)];nums=[x.split(',') for x in rows if len(x.split(','))>=80];seqs=re.findall(r'result=produced seq=(\d+)', ''.join(lines));s['active'].append({'pid':pid,'label':out.stem,'command':[x.decode() for x in cmd if x],'statistical_frames':len(nums),'produced_including_warmup':int(seqs[-1]) if seqs else 0,'last_processing_ms':float(nums[-1][1]) if nums else None})
 except (OSError,ValueError):pass
s['priority_complete']=(O/'PRIORITY_COMPLETE').exists();s['priority_recent']=(O/'priority-suite.log').read_text().splitlines()[-4:] if (O/'priority-suite.log').exists() else [];s['suite_complete']=(O/'SUITE_COMPLETE').exists();s['tail_complete']=(O/'TAIL_COMPLETE').exists();s['thermal_abort']=(O/'THERMAL_ABORT.json').exists();s['temperature_c']={p:int(Path(p).read_text())/1000 for p in glob.glob('/sys/class/thermal/thermal_zone*/temp')};print(json.dumps(s,ensure_ascii=False,indent=2))
