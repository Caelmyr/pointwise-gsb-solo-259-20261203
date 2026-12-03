import sys
sys.path.insert(0,'/workspace/analysis_bridge')
sys.path.insert(0,'/tmp/ohm-wheels')
import numpy as np
from fit import angle_scan, SE_THRESHOLD_S

# fine scan 0.001 deg near the two roots
fine1 = angle_scan('horizontal-original', np.linspace(12.0,13.0,1001))
fine2 = angle_scan('horizontal-original', np.linspace(87.0,88.0,1001))
def root(scan, col):
    d = scan[:,col]-SE_THRESHOLD_S
    i=np.flatnonzero(np.diff(np.sign(d))!=0)[0]
    frac=-d[i]/(d[i+1]-d[i])
    return scan[i,0]+frac*(scan[i+1,0]-scan[i,0])
rv = root(fine1,2)
rh = root(fine2,1)
print(f'vertical lower root: {rv:.4f} deg')
print(f'horizontal upper root: {rh:.4f} deg')
# verify exact root value SE
for label, scan, col in [('v',fine1,2),('h',fine2,1)]:
    i=np.argmin(abs(scan[:,col]-SE_THRESHOLD_S))
    print(label,'nearest point angle',round(scan[i,0],4),'SE',round(scan[i,col],7))

# measured-archive SE summary at actual angles with measured drives
from fit import archive_fit
for name in ['horizontal-original','vertical-original','bridge-center-50','bridge-center-515']:
    r=archive_fit(name, use_measured_drive=True)
    print(f"{name:26s} actual={r['angle']:6.2f}  SE_h={r['se'][0]:.5f} SE_v={r['se'][1]:.5f} rank={r['rank']} both_pass={max(r['se'])<=SE_THRESHOLD_S and r['independent']}")
