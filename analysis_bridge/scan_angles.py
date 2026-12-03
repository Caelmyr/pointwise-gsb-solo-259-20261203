import sys, json
sys.path.insert(0,'/workspace/analysis_bridge')
sys.path.insert(0,'/tmp/ohm-wheels')
import numpy as np
from fit import angle_scan, passing_ranges, SE_THRESHOLD_S

# geometry identical across archives; use horizontal-original mesh
scan = angle_scan('horizontal-original', np.linspace(0,90,9001))
angles, seh, sev, rank = scan.T
print('rank over full range:', set(rank.tolist()))
# boundary points
def crosses(se):
    ok = se <= SE_THRESHOLD_S
    return ok
oh, ov = crosses(seh), crosses(sev)
print('horizontal pass fraction:', oh.mean(), ' vertical pass fraction:', ov.mean())
# find intervals
ranges = passing_ranges(scan)
print(json.dumps(ranges, indent=1))
# table at notable angles
for a in [0,5,10,15,20,20.61,25,30,35,40,45,50,51.5,55,60,65,70,75,77.25,80,85,90]:
    i=int(round(a/90*9000))
    print(f' angle={angles[i]:6.2f}  SE_h={seh[i]:.5f}  SE_v={sev[i]:.5f}  hpass={seh[i]<=SE_THRESHOLD_S}  vpass={sev[i]<=SE_THRESHOLD_S}')
# refined roots via local interpolation
def roots(se):
    diff = se - SE_THRESHOLD_S
    idx=np.flatnonzero(np.diff(np.sign(diff))!=0)
    out=[]
    for i in idx:
        frac = -diff[i]/(diff[i+1]-diff[i])
        out.append(angles[i]+frac*(angles[i+1]-angles[i]))
    return out
print('horizontal roots:', np.round(roots(seh),4))
print('vertical roots  :', np.round(roots(sev),4))
np.save('/workspace/analysis_bridge/angle_scan.npy', scan)
