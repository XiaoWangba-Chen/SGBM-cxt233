#!/usr/bin/env python3
"""Read-only source/kernel/build/binary fingerprints for AI2 handoff."""
from pathlib import Path
import hashlib,json,subprocess
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def command(args):
 p=subprocess.run(args,capture_output=True,text=True,cwd=ROOT)
 return dict(command=args,rc=p.returncode,stdout=p.stdout,stderr=p.stderr)
def main():
 source=list((ROOT/'v1.5/source').rglob('*.hpp'))+list((ROOT/'v1.5/source').glob('*.cpp'))+[ROOT/'v1.5/source/CMakeLists.txt']
 kernels=[ROOT/'v1.5/source/cost.cl',ROOT/'v1.5/source/sgm.cl']
 result={'base':'ca92e15352be967508c3fc567cc737e8ebc4736d',
  'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(source)},
  'kernel_sha256':{str(p.relative_to(ROOT)):sha(p) for p in kernels},
  'tools_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'v2.4-ai1-tools').glob('*.py'))},
  'toolchain':[command(['c++','--version']),command(['cmake','--version'])],
  'builds':{}}
 for mode in ['release','asan']:
  build=ROOT/f'AI1_V24/build-{mode}'
  files=[build/'CMakeCache.txt']+sorted((build/'CMakeFiles').glob('*.dir/flags.make'))+sorted((build/'CMakeFiles').glob('*.dir/link.txt'))
  binaries=[p for p in build.iterdir() if p.is_file() and (p.stat().st_mode&0o111 or p.suffix=='.a')]
  result['builds'][mode]={'config_sha256':{str(p.relative_to(ROOT)):sha(p) for p in files},
   'binary_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(binaries)},
   'benchmark_ldd':command(['ldd',str(build/'custom_benchmark')])}
 result['protected_files_equal_base']={}
 for path in ['v1.5/source/cost.cl','v1.5/source/sgm.cl','v1.5/source/reference_sgm.cpp','v2.4-tools/run_v24.py']:
  old=subprocess.check_output(['git','show',result['base']+':'+path],cwd=ROOT)
  result['protected_files_equal_base'][path]=hashlib.sha256(old).hexdigest()==sha(ROOT/path)
 print(json.dumps(result,indent=2))
if __name__=='__main__':main()
