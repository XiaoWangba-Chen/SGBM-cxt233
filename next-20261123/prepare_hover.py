#!/usr/bin/env python3
from pathlib import Path
import csv,hashlib,json,shutil
ROOT=Path(__file__).resolve().parent
src=ROOT.parents[1]/'20261111-013220-hardware-fly-816x608-epipolar-0.007-hover/live-bench-20261111-013220-3d05f2'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
rows=[]
for side in [0,1]:
    with (src/f'mav0/cam{side}/data.csv').open() as f: rows.append(list(csv.reader(f))[1:])
assert len(rows[0])==len(rows[1])==497
assert sha(src/'calibration_snapshot.yaml')==sha(ROOT.parent/'calibration_snapshot.yaml')
for count in [35,497]:
    out=ROOT/f'data-hover{count}';out.mkdir(exist_ok=True)
    indices=[round(i*(496)/(count-1)) for i in range(count)]
    provenance=[]
    for j,i in enumerate(indices):
        entry={'name':f'{j:03d}.png','source_pair_index':i,'delta_ns':int(rows[1][i][0])-int(rows[0][i][0])}
        for side,name in [(0,'left'),(1,'right')]:
            source=src/f'mav0/cam{side}/data'/rows[side][i][1]
            target=out/name/entry['name'];target.parent.mkdir(exist_ok=True)
            shutil.copy2(source,target)
            entry[name]={'original':rows[side][i][1],'timestamp_ns':int(rows[side][i][0]),'sha256':sha(target)}
        provenance.append(entry)
    (out/'pairs.txt').write_text(''.join(f'{j:03d}.png\n' for j in range(count)))
    (out/'provenance.json').write_text(json.dumps({'source':str(src),'hardware_sync':False,'calibration_association_verified':False,'calibration_sha256':sha(src/'calibration_snapshot.yaml'),'dataset_sha256':sha(src/'dataset.json'),'selection':'uniform entire recording, paired by matching saved-pair order, original skew retained','pairs':provenance},indent=2))
    print(out,count,'skew_ns',min(e['delta_ns'] for e in provenance),max(e['delta_ns'] for e in provenance))
