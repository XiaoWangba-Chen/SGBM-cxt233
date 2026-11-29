#!/usr/bin/env python3
"""CPU-only checks; never creates GPU acceptance stamp or missing golden files."""
from pathlib import Path
import fcntl,hashlib,json,os,shutil,subprocess
ROOT=Path(__file__).resolve().parents[1];BUILD=ROOT/'experiment-build/host-v24';OUT=ROOT/'experiment-build/v2.4-results/correctness'
SOURCE=Path('/home/cxt/SB/zjl_uav/sgbm-benchmark-v2.3-integrated/experiment-build/v2.3-results/correctness/depth-golden-scalar')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def manifest(folder):return {p.name:sha(p) for p in folder.iterdir()}
def main():
 OUT.mkdir(parents=True,exist_ok=True);gold=OUT/'depth-golden'
 if len(manifest(SOURCE))!=140:raise RuntimeError('Independent golden incomplete')
 shutil.copytree(SOURCE,gold,dirs_exist_ok=True);before=manifest(gold)
 if len(before)!=140:raise RuntimeError('Golden must contain exactly 140 files')
 records=[]
 with open('/tmp/sgbm-local-benchmark.lock','a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  for opt in [0,1]:
   env={k:v for k,v in os.environ.items() if not k.startswith(('SGBM_','AI1_','V24_'))};env.update(V24_SPECKLE_OPT=str(opt),SGBM_Q4_DIR=str(gold),SGBM_PROFILE='0',OPENBLAS_NUM_THREADS='1')
   cmd=[str(BUILD/'custom_benchmark'),'/home/cxt/SB/zjl_uav/sgbm-benchmark-v2.0/next-20261123/data-hover35','4','1','0','35','128','avx2','3','0']
   p=subprocess.run(cmd,env=env,capture_output=True,text=True,timeout=180)
   (OUT/f'cpu-golden-opt{opt}.csv').write_text(p.stdout);(OUT/f'cpu-golden-opt{opt}.log').write_text(p.stderr)
   records.append({'opt':opt,'rc':p.returncode,'binary_sha256':sha(BUILD/'custom_benchmark'),'command':cmd})
   if p.returncode:raise RuntimeError(p.stderr[-1500:])
 if before!=manifest(gold):raise RuntimeError('Golden changed')
 (OUT/'golden-integrity.json').write_text(json.dumps({'before':before,'after':manifest(gold),'unchanged':True,'runs':records},indent=2))
 print('PASS CPU opt0/opt1 hover35: 140 independent Q4/LR/Depth files exact; golden SHA256 unchanged. GPU not tested.')
if __name__=='__main__':main()
