#!/usr/bin/env python3
"""Render board-exported depth outputs; no local performance measurement or surrogate ground truth."""
from pathlib import Path
import csv,json
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
R=Path(__file__).resolve().parent
records=[]
def depth(path,backend,index):
    info=dict(line.split() for line in (path/'geometry.txt').read_text().splitlines())
    d=cv2.imread(str(path/f'{index}-{backend}-disparity.png'),-1).astype(np.float32)-32768
    mask=cv2.imread(str(path/f'{index}-{backend}-valid.png'),0)>0
    z=np.full(d.shape,np.nan,np.float32);z[mask]=float(info['fB'])/(d[mask]/16)
    return z,mask
for path in sorted(R.glob('effects-s*-d*')):
    if not path.is_dir():continue
    for index in [0,8,17,26,34]:
        oc,om=depth(path,'opencv',index);sc,sm=depth(path,'custom',index)
        common=om&sm&(oc>=1)&(sc>=1)
        diff=np.abs(oc[common]-sc[common]);n=om.size
        records.append(dict(config=path.name,frame=index,opencv_coverage=float(om.sum()/n),custom_coverage=float(sm.sum()/n),custom_missing_where_opencv_valid=float((om&~sm).sum()/n),custom_extra_where_opencv_invalid=float((~om&sm).sum()/n),common_1_to_8m_pixels=int(common.sum()),mean_abs_disagreement_m=float(diff.mean()) if len(diff) else None,median_abs_disagreement_m=float(np.median(diff)) if len(diff) else None,p95_abs_disagreement_m=float(np.percentile(diff,95)) if len(diff) else None,depth_ground_truth_error='PENDING',obstacle_misses='PENDING'))
    if path.name not in ['effects-s1-d128','effects-s0.5-d64']:continue
    fig,ax=plt.subplots(3,3,figsize=(15,10),layout='constrained')
    cmap=plt.get_cmap('turbo_r').copy();cmap.set_bad('black')
    for row,index in enumerate([8,17,26]):
        raw=cv2.imread(str(path/f'{index}-left.png'),0)
        ax[row,0].imshow(raw,cmap='gray',vmin=0,vmax=255);ax[row,0].set_title(f'Rectified left / sample {index}')
        for column,backend in [(1,'opencv'),(2,'custom')]:
            z,m=depth(path,backend,index)
            im=ax[row,column].imshow(np.ma.masked_invalid(z),cmap=cmap,norm=LogNorm(.4,8))
            ax[row,column].set_title(f'{"OpenCV 4.5.4" if backend=="opencv" else "Custom combined"} / valid {m.mean():.1%}')
        for a in ax[row]:a.set_axis_off()
    cb=fig.colorbar(im,ax=ax[:,1:],shrink=.8);cb.set_label('Rectified depth (m), black = invalid');cb.set_ticks([.4,.6,1,2,4,8]);cb.set_ticklabels(['0.4','0.6','1','2','4','8'])
    fig.suptitle(path.name+' | native RK3576 outputs | no ground truth / no obstacle recall claim')
    fig.savefig(R/(path.name+'-comparison.png'),dpi=135);plt.close(fig)
if records:
    with (R/'effects-analysis.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
print('Rendered qualitative outputs for',len(records),'frame/config combinations')
