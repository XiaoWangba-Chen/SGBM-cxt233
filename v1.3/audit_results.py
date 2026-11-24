#!/usr/bin/env python3
import csv,hashlib,json,subprocess
from pathlib import Path
R=Path(__file__).resolve().parent;O=R/'results'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
backends=['opencv','scalar','avx2','clbt','clblock','clsgm','clsgm_wta']
rows={}; summaries={}
for b in backends:
 p=O/f'long-{b}-t4.json';s=json.loads(p.read_text());summaries[b]=s
 r=list(csv.DictReader((O/f'long-{b}-t4.csv').open()));rows[b]=r
 assert len(r)==525 and s['warmup']==50 and s['frames']==525 and s['exit_code']==0
 assert s['binary_sha256']==sha(R/'build/custom_benchmark')
 assert s['affinity']=='0-11 (P cores)' and s['threads']==4
 assert s['kernel_sha256']=={k:sha(R/'source'/k) for k in ['cost.cl','sgm.cl']}
 if b!='opencv':
  for x,y in zip(rows['scalar'],r):
   for field in ['sampled','matched','valid','left_positive','right_outside','lr_candidates','lr_rejected']:
    assert x[field]==y[field],(b,field)
 if b.startswith('cl'):
  for x in r:
   assert int(x['left_h2d_bytes'])+int(x['right_h2d_bytes'])==11907072
   assert int(x['left_writes'])+int(x['right_writes'])==4
   expected={'clbt':107163648,'clblock':214327296,'clsgm':214327296,'clsgm_wta':1984512}[b]
   assert int(x['left_d2h_bytes'])+int(x['right_d2h_bytes'])==expected
   if 'left_box_h' in x:
    assert abs(float(x['left_box_h'])+float(x['left_box_v'])-float(x['left_block_gpu']))<1e-6
    assert abs(float(x['right_box_h'])+float(x['right_box_v'])-float(x['right_block_gpu']))<1e-6
    assert int(x['left_device_bytes'])+int(x['right_device_bytes'])>0
    assert int(x['left_launches'])+int(x['right_launches'])=={'clbt':38,'clblock':456,'clsgm':12,'clsgm_wta':14}[b]
   if b in ['clsgm','clsgm_wta']:assert int(x['left_reads'])+int(x['right_reads'])==2
for b in backends[1:]:
 s=json.loads((O/f'q4-{b}.json').read_text());assert s['exit_code']==0 and s['frames']==35
assert 'PASS hover35 both sides' in (O/'sgm-correctness.log').read_text()
assert 'PASS crafted WTA' in (O/'wta-correctness.log').read_text()
manifest=R/'evidence/v12-preserved.sha256';subprocess.run(['sha256sum','--status','-c',str(manifest)],cwd=R.parent,check=True)
old=json.loads((R.parent/'v1.2/evidence/provenance-final.json').read_text())
assert subprocess.check_output(['git','-C',str(R.parent/'next-20261123/source'),'status','--short'],text=True)==old['original_nested_status']
for k,v in old['dataset_sha256'].items():
 assert sha(R.parent/k)==v
unchanged=[]
for f in ['custom_sgbm_avx2.hpp','custom_sgbm_path.hpp','custom_sgbm_select.hpp','custom_sgbm_options.hpp','reference_sgm.cpp']:
 assert sha(R/'source'/f)==sha(R.parent/'v1.2/source'/f);unchanged.append(f)
prefix=lambda text:text[text.index('custom_sgbm.hpp'):text.index('CustomSgbm::CustomSgbm')]
assert prefix((R/'source/custom_sgbm.cpp').read_text())==prefix((R.parent/'v1.2/source/custom_sgbm.cpp').read_text())
e=dict(pass_all=True,formal_frames=3675,formal_warmups=350,backend_count=7,binary_sha256=sha(R/'build/custom_benchmark'),kernels={k:sha(R/'source'/k) for k in ['cost.cl','sgm.cl']},unchanged_cpu_math=unchanged,q4_depth_lr_files={p.name:sha(p) for p in (R/'q4-custom').iterdir()},source={str(p.relative_to(R)):sha(p) for p in (R/'source').rglob('*') if p.is_file()})
(O/'audit.json').write_text(json.dumps(e,indent=2));print('PASS audit: 7 x 525 frames; fresh binary/kernel hashes; exact output counts; transfer bytes; all 35-pair final Q4/LR/depth checks; V1.2 unchanged')
