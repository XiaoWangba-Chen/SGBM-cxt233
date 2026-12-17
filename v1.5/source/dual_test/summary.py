import csv,json,statistics as st
from pathlib import Path
D=Path('trial2')
rows=list(csv.DictReader(open(D/'means.csv')))
for a in ['C0','A','B','AB','control']:
 r=[x for x in rows if x['group']==a and x['phase'].startswith('fast')]
 p=[x for x in rows if x['group']==a and x['phase']=='diag'][0]
 print(a,*[round(st.mean(float(x[k]) for x in r),4) for k in 'submit_wait_ms processing_ms cpu_ms host_overlap_ms worker_wait_ms left_device_bytes'.split()],max(int(x['rss_kib']) for x in r))
 print('diag',*[round(float(p[k]),4) for k in 'left_bt_block_fused left_box_v right_bt_block_fused right_box_v right_gather_ms right_patch_ms left_path0 right_path0 left_path2 right_path2 left_device_copy_ms right_device_copy_ms left_device_copy_bytes right_device_copy_bytes'.split()])
for d in ['trial1','trial2']:
 print(d,sum(json.loads(x)['seconds'] for x in open(d+'/runs.jsonl')))
