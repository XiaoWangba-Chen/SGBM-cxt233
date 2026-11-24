import csv,hashlib,json,re,statistics,subprocess
from pathlib import Path
R=Path(__file__).resolve().parent;ROOT=R.parent;O=R/'results'
labels=[f'long-{b}-t4' for b in ['opencv','scalar','avx2','clbt','clblock']]+[f'long-{b}-t1' for b in ['opencv','scalar','avx2']]
entries={};rows={};bhash=hashlib.sha256((R/'build/custom_benchmark').read_bytes()).hexdigest()
for label in labels:
 d=json.loads((O/f'{label}.json').read_text());rs=list(csv.DictReader((O/f'{label}.csv').open()));assert len(rs)==525
 assert d['frames']==525 and d['warmup']==50 and d['exit_code']==0
 assert d['affinity']=='0-11 (P cores)' and d['unique_pairs']==35
 assert d['binary_sha256']==bhash
 log=(O/f'{label}.log').read_text();assert 'produced=575 rejected=0 processing_failures=0 output_failures=0' in log
 for k in ['processing_ms','cpu_ms','submit_wait_ms']:
  assert abs(statistics.mean(float(r[k]) for r in rs)-d[k]['mean'])<1e-8
 entries[label]=d;rows[label]=rs
for b in ['avx2','clbt','clblock']:
 for key in ['sampled','matched','valid']:
  assert [r[key] for r in rows[f'long-{b}-t4']]==[r[key] for r in rows['long-scalar-t4']]
for b,bytes_,reads in [('clbt',107163648,38),('clblock',214327296,152)]:
 d=entries[f'long-{b}-t4'];assert d['stages']['h2d_bytes']['mean']==11907072;assert d['stages']['d2h_bytes']['mean']==bytes_;assert d['stages']['reads']['mean']==reads
 q=json.loads((O/f'q4-selected-{b}.json').read_text());assert q['frames']==35 and q['exit_code']==0 and q['binary_sha256']==bhash
fail=json.loads((O/'expected-failure.json').read_text());assert fail['actual_exit']==5
initial=json.loads((R/'evidence/provenance.json').read_text())
assert initial['original_nested_status']==subprocess.check_output(['git','-C',str(ROOT/'next-20261123/source'),'status','--short'],text=True)
for f,sha in initial['data'].items():assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==sha
assert 'PASS hover35' in (O/'correctness.log').read_text();assert 'PASS hover35' in (O/'correctness-compact.log').read_text()
assert '100% tests passed' in (O/'cpu-tests-final.log').read_text()
reports=['CPU_BASELINE_UPDATE.md','OPENCL_BT.md','OPENCL_BLOCK.md','CORRECTNESS.md','RESULTS.md','NEXT_STEP.md']
for name in reports:
 text=(ROOT/name).read_text();assert len(text)>1000
 for link in re.findall(r'\]\(([^)]+)\)',text):
  if not link.startswith(('http','/')):assert (ROOT/link).exists(),(name,link)
summary={'status':'PASS','formal_groups':8,'formal_frames':4200,'frames_per_group':525,'measured_binary_sha256':bhash,'q4_selected_backend_frames':70,'dataset_unchanged':True,'original_nested_worktree_status_unchanged':True,'formal_custom_sample_match_valid_sequences_exact':True,'all_six_reports_and_links_present':True}
(O/'audit.json').write_text(json.dumps(summary,indent=2));print(summary)
