import glob,json,time
from pathlib import Path
R=Path('/home/hzhy/sgbm-benchmark/rk3576-v2.0');O=R/'results'
paths=glob.glob('/sys/class/devfreq/*/cur_freq')+glob.glob('/sys/class/devfreq/*/load')+glob.glob('/sys/class/devfreq/*/max_freq')+glob.glob('/sys/class/thermal/thermal_zone*/temp')+glob.glob('/sys/devices/system/cpu/cpufreq/policy*/scaling_cur_freq')+['/proc/stat','/proc/meminfo','/proc/uptime']
paths+=glob.glob('/sys/devices/system/cpu/cpufreq/policy*/scaling_max_freq')+glob.glob('/sys/devices/system/cpu/cpufreq/policy*/scaling_min_freq')+glob.glob('/sys/class/thermal/cooling_device*/cur_state')+glob.glob('/sys/class/thermal/cooling_device*/type')
paths+=['/sys/devices/platform/27800000.gpu/'+x for x in ['total_gpu_mem','private_gpu_mem','utilisation','gpuinfo']]
with (O/'global-telemetry.jsonl').open('a',buffering=1) as f:
 while not (O/'TAIL_COMPLETE').exists():
  s={'time':time.time(),'values':{}}
  for p in paths+glob.glob('/sys/devices/platform/27800000.gpu/kprcs/*/*gpu_mem'):
   try:s['values'][p]=Path(p).read_text().strip()
   except OSError as e:s['values'][p]={'error':str(e)}
  f.write(json.dumps(s)+'\n');time.sleep(1)
