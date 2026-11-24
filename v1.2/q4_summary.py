from pathlib import Path
import cv2,json,numpy as np,hashlib
R=Path(__file__).resolve().parent
summary={'frames':35,'maps':70,'source':'rectified adapter output, Q4 signed int16 decoded losslessly from PNG','custom_exact_backends':['scalar','avx2','clbt','clblock-uint16'],'sides':[]}
for side in [0,1]:
 counts={'pixels':0,'custom_noninvalid':0,'custom_positive':0,'opencv_noninvalid':0,'opencv_positive':0,'opencv_custom_exact':0,'joint_valid':0,'joint_valid_exact':0,'joint_valid_within_1px':0}
 invalid=-16 if side==0 else -2064
 for i in range(35):
  fn=f'frame{i}-side{side}.png'
  a=cv2.imread(str(R/'q4-custom'/fn),cv2.IMREAD_UNCHANGED).astype(np.int32)-32768
  b=cv2.imread(str(R/'q4-opencv'/fn),cv2.IMREAD_UNCHANGED).astype(np.int32)-32768
  assert a.shape==(608,816) and b.shape==a.shape
  av=a!=invalid;bv=b!=invalid;joint=av&bv
  counts['pixels']+=a.size;counts['custom_noninvalid']+=int(av.sum());counts['custom_positive']+=int((a>0).sum());counts['opencv_noninvalid']+=int(bv.sum());counts['opencv_positive']+=int((b>0).sum());counts['opencv_custom_exact']+=int((a==b).sum());counts['joint_valid']+=int(joint.sum());counts['joint_valid_exact']+=int(((a==b)&joint).sum());counts['joint_valid_within_1px']+=int(((np.abs(a-b)<=16)&joint).sum())
 summary['sides'].append(dict(side=side,**counts))
summary['baseline_q4_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (R/'q4-custom').glob('*.png')}
(R/'results/q4-summary.json').write_text(json.dumps(summary,indent=2));print({k:v for k,v in summary.items() if k!='baseline_q4_sha256'})
