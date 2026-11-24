#!/usr/bin/env python3
from pathlib import Path
import json,sys,time
R=Path(__file__).resolve().parent
mode=sys.argv[1]
if mode=='lock':
    initial=json.loads((R/'evidence/state.json').read_text())
    settings={k:v.strip() for k,v in initial.items() if k.endswith(('/scaling_min_freq','/scaling_max_freq','/scaling_governor'))}
    target=R/'frequency-original.json'
    if not target.exists():target.write_text(json.dumps(settings,indent=2))
    for policy,frequency in [('policy0','1008000'),('policy4','1608000')]:
        p=Path('/sys/devices/system/cpu/cpufreq')/policy
        (p/'scaling_min_freq').write_text('408000')
        (p/'scaling_max_freq').write_text(frequency)
        (p/'scaling_min_freq').write_text(frequency)
        (p/'scaling_governor').write_text('performance')
    print('Temporary: little=1008MHz, big=1608MHz. Thermal protection remains active.')
elif mode=='restore':
    settings=json.loads((R/'frequency-original.json').read_text())
    for policy in ['policy0','policy4']:
        p=Path('/sys/devices/system/cpu/cpufreq')/policy
        (p/'scaling_min_freq').write_text('408000')
        for name in ['scaling_max_freq','scaling_min_freq','scaling_governor']:
            key=str(p/name);(p/name).write_text(settings[key])
    print('Original CPU policy requests restored; kernel thermal limits still apply.')
else:raise ValueError(mode)
state={}
for policy in ['policy0','policy4']:
 for name in ['scaling_min_freq','scaling_max_freq','scaling_governor','scaling_cur_freq']:
  p=Path('/sys/devices/system/cpu/cpufreq')/policy/name;state[str(p)]=p.read_text().strip()
(R/f'frequency-{mode}-observed.json').write_text(json.dumps(state,indent=2))
print(state)
