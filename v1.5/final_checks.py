#!/usr/bin/env python3
"""Run AFTER benchmarks: explicit failure and dispatch checks, not performance data."""
import hashlib,json,os,subprocess
from pathlib import Path
R=Path(__file__).resolve().parent;ROOT=R.parent;E=R/'evidence';B=R/'build/custom_benchmark'
base=['taskset','-c','0-11',str(B),str(ROOT/'next-20261123/data-hover35'),'4','1','0','1','128']
env={**os.environ,'ACE_UNAV_TRACE':'summary','SGBM_PROFILE':'1','SGBM_DISPATCH_TRACE':'1','SGBM_SGM_WG':'64','SGBM_SGM_TILE':'0','SGBM_WTA_LAYOUT':'0'}
r=subprocess.run(base+['clsgm_wta','3','0'],env={**env,'SGBM_CL_DEVICE':'DOES_NOT_EXIST'},capture_output=True,text=True)
(E/'gpu-failure.log').write_text(r.stdout+'\n'+r.stderr)
assert r.returncode!=0 and 'OpenCL GPU selection failed' in r.stderr
checks={'gpu_failure_exit':r.returncode}
for backend in ['avx2','clbt','clblock','clsgm_wta','opencv']:
 e={**env,'SGBM_CL_DEVICE':'NVIDIA'}
 if backend=='opencv':e['SGBM_BUILD_INFO']='1'
 r=subprocess.run(base+[backend,'3','0'],env=e,capture_output=True,text=True)
 (E/f'dispatch-{backend}.log').write_text('Dispatch smoke: 1 frame, no warmup; not performance data.\n'+r.stdout+'\n'+r.stderr)
 assert r.returncode==0,(backend,r.returncode)
 if backend in ['avx2','clbt','clblock']:assert 'avx2=1' in r.stderr and 'cpu_kernel=3' in r.stderr
 if backend=='clsgm_wta':assert 'OpenCL SGM selected=' in r.stderr
 checks[backend]=r.returncode
checks['binary_sha256']=hashlib.sha256(B.read_bytes()).hexdigest()
checks['opencv_cpu_disable_env']=os.environ.get('OPENCV_CPU_DISABLE')
checks['opencv_enable_nonfree_env']=os.environ.get('OPENCV_ENABLE_NONFREE')
(E/'final-checks.json').write_text(json.dumps(checks,indent=2));print('PASS explicit GPU failure, AVX2 dispatch, GPU tail dispatch and final GPU selection')
