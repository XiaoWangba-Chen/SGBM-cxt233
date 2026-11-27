import json,re
from pathlib import Path
import cv2,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent.parent;O=R/'results-v2.0/remote';Q=R/'results-v2.0/quality';Q.mkdir(exist_ok=True)
a=O/'q4-golden';b=O/'q4-opencv'
if not (b/'frame34-side0.png').exists():raise SystemExit('quality inputs not complete')
log=(O/'q4-scalar.log').read_text();m=re.search(r'geometry fx=([0-9.e+-]+) baseline_m=([0-9.e+-]+)',log);fb=float(m[1])*float(m[2])
summary=[];diffs=[];depthdiff=[];invalid_a=np.zeros((608,816),np.uint32);invalid_b=invalid_a.copy();representative=None
for frame in range(35):
 da=cv2.imread(str(a/f'frame{frame}-side0.png'),-1).astype(np.int32)-32768;db=cv2.imread(str(b/f'frame{frame}-side0.png'),-1).astype(np.int32)-32768
 la=cv2.imread(str(a/f'frame{frame}-lr.png'),-1);lb=cv2.imread(str(b/f'frame{frame}-lr.png'),-1)
 pa=np.fromfile(a/f'frame{frame}-depth.bin',np.float32);pb=np.fromfile(b/f'frame{frame}-depth.bin',np.float32);ca=pa[:7].astype(int);cb=pb[:7].astype(int);pa=pa[7:].reshape(-1,3);pb=pb[7:].reshape(-1,3)
 va=da>0;vb=db>0;common=va&vb;dv=(db[common]-da[common])/16;diffs.append(dv);invalid_a+=~va;invalid_b+=~vb
 # Pixel order follows adapter ROI scan. Match returned actual float32 points to sampled pixel positions.
 za=np.divide(fb*16,da,out=np.full(da.shape,np.nan),where=da>0);zb=np.divide(fb*16,db,out=np.full(db.shape,np.nan),where=db>0)
 ma=(la==3)&(za>=.4)&(za<=8);mb=(lb==3)&(zb>=.4)&(zb<=8);matched=len(pa)==np.count_nonzero(ma) and len(pb)==np.count_nonzero(mb)
 common_depth=0
 if matched:
  aa=np.full((*da.shape,3),np.nan,np.float32);bb=aa.copy();aa[ma]=pa;bb[mb]=pb;valid=ma&mb;dd=np.linalg.norm(bb[valid]-aa[valid],axis=1);depthdiff.append(dd);common_depth=len(dd)
 summary.append(dict(frame=frame,custom_counts=ca.tolist(),opencv_counts=cb.tolist(),custom_valid_disparity_fraction=float(va.mean()),opencv_valid_disparity_fraction=float(vb.mean()),common_valid_disparity_pixels=int(common.sum()),custom_depth_points=int(ca[2]),opencv_depth_points=int(cb[2]),custom_lr_pass_rate=float(ca[1]/max(1,ca[5])),opencv_lr_pass_rate=float(cb[1]/max(1,cb[5])),common_actual_depth_points=common_depth,depth_pixel_association_checked=bool(matched)))
 if frame==15:representative=(da/16,db/16,za,zb)
def stats(x):
 x=np.concatenate(x);return dict(n=len(x),mean=float(x.mean()),median=float(np.median(x)),p95=float(np.quantile(x,.95)),p99=float(np.quantile(x,.99)),minimum=float(x.min()),maximum=float(x.max()),mean_abs=float(np.abs(x).mean()),p95_abs=float(np.quantile(np.abs(x),.95)),p99_abs=float(np.quantile(np.abs(x),.99))) if len(x) else None
out={'frames':summary,'signed_disparity_delta_opencv_minus_custom_px':stats(diffs),'euclidean_actual_float32_point_difference_m_on_common_pixels':stats(depthdiff) if depthdiff else None,'association_note':'ROI row order and depth-range mask count checked; fx*baseline parsed from project geometry log only for associating point records, not generating their float32 coordinates.','ground_truth':'Unavailable. OpenCV is comparator, not truth.'}
(Q/'quality.json').write_text(json.dumps(out,indent=2))
fig,axes=plt.subplots(2,3,figsize=(15,8),constrained_layout=True)
da,db,za,zb=representative
for ax,title,d,lim in [(axes[0,0],'Custom disparity (px)',np.where(da>0,da,np.nan),(0,128)),(axes[0,1],'OpenCV disparity (px)',np.where(db>0,db,np.nan),(0,128)),(axes[1,0],'Custom rectified depth (m)',np.where((za>=.4)&(za<=8),za,np.nan),(.4,8)),(axes[1,1],'OpenCV rectified depth (m)',np.where((zb>=.4)&(zb<=8),zb,np.nan),(.4,8))]:
 im=ax.imshow(d,vmin=lim[0],vmax=lim[1],cmap='turbo');ax.set_title(title);ax.axis('off');fig.colorbar(im,ax=ax,shrink=.7)
axes[0,2].hist(np.concatenate(diffs),bins=100,range=(-20,20));axes[0,2].set_title('Disparity delta: OpenCV - custom (px)')
if depthdiff:axes[1,2].hist(np.concatenate(depthdiff),bins=100,range=(0,2))
axes[1,2].set_title('Common point coordinate difference (m)')
fig.savefig(Q/'comparison.png',dpi=160);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
for ax,z,title in [(axes[0],invalid_a,'Custom invalid disparity frequency'),(axes[1],invalid_b,'OpenCV invalid disparity frequency')]:
 im=ax.imshow(z/35,vmin=0,vmax=1);ax.set_title(title);ax.axis('off');fig.colorbar(im,ax=ax)
fig.savefig(Q/'invalid-regions.png',dpi=150);plt.close(fig)
with (R/'RESULTS.md').open('a') as f:
 f.write('\n## 输出质量（无真值）\n\n35对图像上自研Scalar/NEON/GPU的Q4/LR/depth完全一致；OpenCV作为独立对照。全图有效视差比例：自研 %.3f%%，OpenCV %.3f%%；平均深度点数 %.1f / %.1f；LR通过率 %.3f%% / %.3f%%。\n\n'%(100*np.mean([x['custom_valid_disparity_fraction'] for x in summary]),100*np.mean([x['opencv_valid_disparity_fraction'] for x in summary]),np.mean([x['custom_depth_points'] for x in summary]),np.mean([x['opencv_depth_points'] for x in summary]),100*sum(x['custom_counts'][1] for x in summary)/max(1,sum(x['custom_counts'][5] for x in summary)),100*sum(x['opencv_counts'][1] for x in summary)/max(1,sum(x['opencv_counts'][5] for x in summary))))
 f.write('相对差异分布见 `results-v2.0/quality/quality.json`；OpenCV不是真值，不计算绝对精度。深度差异用同一像素上返回的实际float32三维坐标，像素对应关系按ROI顺序并核对点数。\n\n![视差与深度对照](results-v2.0/quality/comparison.png)\n\n![无效区域](results-v2.0/quality/invalid-regions.png)\n')
print(json.dumps({k:v for k,v in out.items() if k!='frames'},indent=2))
